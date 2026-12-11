# Paper-4 number macros (contract between `analysis.py` and `agrivlm/paper_dx/`)

`future/14_candx/analysis.py` writes `outputs/f14/numbers.tex` with one `\newcommand` per macro below (values only,
no `%` sign, one decimal for percentages, p-values via `fmt_p` of `scripts/paper_numbers.py`, e.g. `0.003` or
`<0.001`). The paper copies it to `agrivlm/paper_dx/generated/numbers.tex`; until then
`generated/numbers.tex` holds the same names defined as `??` (`\providecommand`). LaTeX names are letters only.
Unavailable values are written as `n/a`.

"Diagnosis accuracy" = image-level accuracy (%) on the canonical question (official F1 >= 0.5 against any gold name).
Folds = the 5 category folds pooled (each image once as novel); `full` setting = mean over seeds 0-2 on the 97 test images.

## Diagnosis accuracy, novel images, `full` memory (fold models)
| Macro | Meaning |
|---|---|
| `\dxNovSFT` | SFT, no context |
| `\dxNovSFTraw` | SFT + raw cases (best previous memory method) |
| `\dxNovSFTcand` | SFT + candidate context, no CanDx training |
| `\dxNovTop` | memory top-1 candidate name (no VLM) |
| `\dxNovCanDx` | CanDx (rho = 0.5) |
| `\dxNovCanDxZero` | CanDx without renaming (rho = 0) |
| `\dxNovRetrained` | `full`-setting SFT (trained on all categories) on the test images of held-out categories |
| `\dxNovCanDxTest` | CanDx on the same test-image subset as `\dxNovRetrained` |
| `\dxNovOracle` | true category among the 5 candidates (recall@5, ceiling of picking from the list) |

## Other memories and image groups
| Macro | Meaning |
|---|---|
| `\dxPhotoSFTraw`, `\dxPhotoTop`, `\dxPhotoCanDx` | novel images, `photo1` memory (one expert photo) |
| `\dxNovSeenSFT`, `\dxNovSeenCanDx` | novel images, `seen` memory (no expert photo of the new disease): SFT + raw cases, CanDx |
| `\dxSeenSFT`, `\dxSeenSFTraw`, `\dxSeenTop`, `\dxSeenCanDx` | seen-category test images, fold models, `seen` memory |
| `\dxFullSFT`, `\dxFullTop`, `\dxFullCanDx` | `full` setting, test images, mean of 3 seeds |
| `\recTopOneNov`, `\recTopFiveNov` | candidate recall@1 / @5, novel images, `full` memory |
| `\recTopOneSeen`, `\recTopFiveSeen` | candidate recall@1 / @5, seen test images |

## Paired tests (points of difference and p-value, novel images, `full` memory)
| Macro | Meaning |
|---|---|
| `\dPrimary`, `\pPrimary` | CanDx minus SFT + raw cases (primary endpoint) |
| `\dRename`, `\pRename` | CanDx minus CanDx (rho = 0) |
| `\dTop`, `\pTop` | CanDx minus memory top-1 |
| `\dCand`, `\pCand` | CanDx minus SFT + candidate context (no training) |
| `\dSeen`, `\pSeen` | seen images: CanDx minus SFT (no context) |
| `\ciSeen` | 95% paired-bootstrap interval of `\dSeen`, written as `[a, b]` (non-inferiority margin -3) |

## VQA-Bench official scores (429 Q; `full` setting, mean of 3 seeds unless stated)
| Macro | Meaning |
|---|---|
| `\vqaClosedSFT`, `\vqaOpenSFT` | SFT, no context |
| `\vqaClosedSFTraw`, `\vqaOpenSFTraw` | SFT + raw cases |
| `\vqaClosedCanDx`, `\vqaOpenCanDx` | CanDx with candidate context |
| `\pVqaClosed`, `\pVqaOpen` | CanDx vs SFT (paired, seed-averaged per question) |
| `\vqaNovOpenSFT`, `\vqaNovOpenSFTraw`, `\vqaNovOpenCanDx` | folds: open F1 on novel-category test questions, `full` memory |
| `\vqaNovClosedSFT`, `\vqaNovClosedCanDx` | folds: closed accuracy on novel-category test questions |

## Certified differential (alpha = 0.1 unless the name ends in `B` = alpha 0.2; CanDx, `full` memory)
| Macro | Meaning |
|---|---|
| `\covSeen`, `\covSeenB` | empirical coverage on seen evaluation images (mean over 1,000 calibration splits) |
| `\covViol` | share of calibration splits with coverage below 1 - alpha - 0.05 (validity check) |
| `\covNovel`, `\covNovelB` | coverage on novel images (calibrated on seen) |
| `\truthNovel`, `\truthNovelB` | novel images whose set really contains a correct name (%; images escalated with an infinite threshold count as not covered here) |
| `\setSeen`, `\setNovel` | mean set size |
| `\shareAnswer`, `\shareDiff`, `\shareEsc` | action shares (%), novel + seen evaluation images |
| `\harmAnswer` | wrong direct answers (% of all evaluation images) |
| `\covSampling`, `\setSampling` | baseline pool = 10 student samples (SFT): coverage, set size, novel images |
| `\covMemory`, `\setMemory` | baseline pool = memory candidates scored by similarity only, novel images |

## Counts and cost
| Macro | Meaning |
|---|---|
| `\nNovelImages`, `\nSeenImages`, `\nCalImages` | images per role, summed over folds |
| `\nCategories`, `\nFolds`, `\nIdQuestions` | 102, 5, 38 |
| `\nameInContext` | % of novel-category test questions whose raw-case context names the category (plan 13: 31.2) |
| `\cpuPlain`, `\cpuCandx` | CPU seconds per answer without / with candidate context (4 threads), if measured |

## Addendum A — open-world differential (README Addendum A; CanDx, `full` memory, novel images)
Label space = pool ∪ {NONE}; calibrated on the other held-out categories of the same fold (1,000 random category
splits per fold; values = mean over folds x splits). "Subsampling" = one random image per calibration category
(finite-sample valid); "weighted" = all calibration images weighted 1/n per category (approximate). alpha = 0.1
unless the name ends in `B` (alpha = 0.2).
| Macro | Meaning |
|---|---|
| `\owCov`, `\owCovB` | coverage on test-half novel images, subsampling version (truth label, NONE included, in the set) |
| `\owCovPooled` | coverage, weighted (pooled 1/n) version, alpha = 0.1 |
| `\owViol` | share of (fold, split) pairs with coverage below 1 - alpha - 0.05, subsampling version |
| `\owSet` | mean set size (NONE counts as an entry) |
| `\owAnswer`, `\owDiff`, `\owEsc` | action shares (%): answer / differential / escalate (NONE in set or > 3 names) |
| `\owHarm` | wrong direct answers (% of evaluated images) |
| `\owTruth` | % of images whose set contains a real correct name |
| `\owEscSeenCal` | escalation share of the pre-registered seen-calibrated differential (alpha = 0.1, calibrated on cal images) on novel images |

## Addendum B (post hoc) — exploratory, written after the fold results were read
Candidate re-ranking and learned scores (README Addendum B). Learned = conditional logit over the pool entries with
features [memory similarity, gap to the top similarity, rank, student mean log-probability, greedy-answer match],
fitted for each fold on the novel images of the other four folds (cross-fitting). CanDx pool, `full` memory, folds
pooled.
| Macro | Meaning |
|---|---|
| `\rrStudent` | novel images: top-1 accuracy (%) choosing the memory candidate with the highest student mean token log-prob |
| `\rrTop` | novel images: memory top-1 candidate (by similarity) |
| `\rrLearned` | novel images: top-1 of the learned scorer |
| `\rrLearnedSeen` | seen-category test images: top-1 of the learned scorer |
| `\pLearnedTop` | paired bootstrap p, learned vs memory top-1, novel images |
| `\lbCov`, `\lbSet`, `\lbAnswer`, `\lbDiff`, `\lbEsc`, `\lbHarm`, `\lbTruth` | Addendum-A open-world procedure (NONE option, one image per calibration category) with the learned scores, alpha = 0.2: coverage, set size, action shares, wrong direct answers, truth in set (%) |
| `\lbCovA`, `\lbEscA` | the same at alpha = 0.1: coverage, escalation share |
| `\lsCov`, `\lsEsc` | pre-registered seen-calibrated LAC sets (calibrated on cal images) with the learned scores, alpha = 0.2, measured on novel images: coverage, escalation share |

## Paper extras — VQA-Bench, novel-category test questions (folds pooled; each test question is novel in one fold)
Open F1 / closed accuracy (%). Identification = OPEN questions matching `agrivlm.cct.ID_RE`; other = remaining OPEN.
| Macro | Meaning |
|---|---|
| `\vqaNovOpenSFTcand`, `\vqaNovClosedSFTcand` | SFT + candidate context (no CanDx training) |
| `\vqaNovOpenRetrained`, `\vqaNovClosedRetrained` | `full`-setting SFT (no context, mean of seeds 0-2) on the same pooled questions |
| `\dRetrained`, `\pRetrained` | open F1: folds CanDx (`full` memory) minus the retrained reference, paired per question |
| `\vqaNovIdSFTraw`, `\vqaNovIdCanDx`, `\vqaNovIdTop` | identification questions: SFT + raw cases, CanDx, memory top-1 candidate name (open F1) |
| `\vqaNovOtherSFTraw`, `\vqaNovOtherCanDx` | other open questions: SFT + raw cases, CanDx (open F1) |
| `\vqaNovOpenHybrid`, `\pHybrid` | POST HOC: memory top-1 name on identification questions, CanDx elsewhere (open F1); paired p vs CanDx |
| `\vqaNovOpenCanDxZero`, `\vqaNovOpenCanDxSub`, `\pVqaRename` | CanDx rho = 0 and CanDx on the questions where rho = 0 exists (open F1); paired p |

## Paper extras 2 — values the paper used to copy by hand (folds pooled; novel = held-out-category test questions / images)
alpha = 0.1 unless the name ends in `B` (alpha 0.2); in the `lb...A` names A = alpha 0.1, `\lbViol` = alpha 0.2.
| Macro | Meaning |
|---|---|
| `\pVqaNovOpen`, `\pVqaNovClosed` | paired p, CanDx vs SFT + raw cases (`full` memory), novel questions, open F1 / closed accuracy |
| `\pVqaNovOpenSFT` | paired p, CanDx vs SFT (no context), novel questions, open F1 |
| `\vqaSeenOpenSFT`, `\vqaSeenClosedSFT`, `\vqaSeenOpenCanDx`, `\vqaSeenClosedCanDx` | seen-category test questions: SFT no context / CanDx with the `seen` memory |
| `\nRename` | number of novel images in the rho = 0 vs rho = 0.5 test (`full` memory) |
| `\dRenameSeen`, `\pRenameSeen` | seen images: CanDx minus CanDx (rho = 0), `seen` memory, and paired p |
| `\dxPhotoP` | paired p, CanDx vs SFT + raw cases, novel images, `photo1` memory |
| `\pLearnedFree` | paired p, learned re-ranker vs CanDx free text, novel images, `full` memory (post hoc) |
| `\setNovelB`, `\shareAnswerB`, `\shareDiffB`, `\shareEscB`, `\harmAnswerB` | pre-registered differential at alpha 0.2 (as `\setNovel`, `\shareAnswer`, ...) |
| `\owViolB`, `\owTruthB`, `\owSetB`, `\owAnswerB`, `\owDiffB`, `\owEscB`, `\owHarmB` | Addendum A, subsampling, alpha 0.2 |
| `\lbViolA`, `\lbTruthA`, `\lbSetA`, `\lbAnswerA`, `\lbDiffA`, `\lbHarmA` | Addendum B, learned scores, open-world subsampling, alpha 0.1 |
| `\lbViol` | the same, violation share, alpha 0.2 |

## Addendum C (robustness; README) — produced by analysis_c.sh, not part of numbers.tex
- C1 (3 training seeds): `outputs/f14c/numbers.tex` — the same macros as `outputs/f14/numbers.tex`, computed with seeds
  0–2 of the fold models (per-item correctness averaged over seeds). Conformal sections stay seed 0.
- C2 (Qwen2.5-VL-3B): `outputs/f14_q3b/analysis/numbers.tex` — same macros; sections needing `cand`/`samples`
  files are `n/a` (not run for C2).
- C3 (phi-4 judge): `outputs/f14_judge/summary.json`, `tab_judge.tex`, `judge_analysis.txt`.
