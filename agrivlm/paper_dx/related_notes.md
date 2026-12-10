# CanDx — related work and novelty check (2026-12-10)

Web search and page reads worked. Every paper below had its arXiv, ACL Anthology, PMLR or Crossref page
opened. CVF open access, OpenReview, dblp and nature.com refused automated access, so some venues and
pages come from arXiv comments or search listings; `refs_new.bib` notes each source. Not opened and
**not cited**: Lamm & Keuper, "A Visual RAG pipeline for few-shot fine-grained product classification"
(CVPRW 2025, CVF 403). Open it by hand before citing. RAFT's COLM 2024 venue (given in `paper3/refs.bib`)
**could not be confirmed**, so it is cited as arXiv. The brief's title for Zhang et al. (NeurIPS 2024) is
wrong. The real title is "Why are Visually-Grounded Language Models Bad at Image Classification?".

## Closest prior work and how CanDx differs

### (a) Retrieved candidate names, retrieval-augmented MLLMs
- **RAR** — Liu, Sun, Zang, Li, Zhang, Dong, Xiong, Lin, Wang. arXiv:2403.13805, 2024 (no venue). `liu2024rar`.
  A CLIP retriever gets the top-k (default **k = 5**) class names from a memory, and an MLLM ranks them. The MLLM is
  fine-tuned on ~30k FGVC-Aircraft ranking samples with **shuffled category labels**.
  *Diff:* RAR's output is a class ranking for classification. CanDx answers free-form VQA with a 0.9B student and
  replaces the true name with an unseen invented name. CanDx is also evaluated on held-out categories and adds conformal sets.
  **This is the main threat for (i).**
- **DeepTaxon** — J. Wang et al. (11 authors, incl. T.-S. Chua). arXiv:2604.24029, 2026. `wang2026deeptaxon`.
  Retrieves the top-k candidate species, each with exemplar images and labels. Qwen2.5-VL-7B gets SFT plus RL to
  reason over them. A sample is called "novel" when the index lacks evidence.
  *Diff:* 7B model, species taxonomy, no renaming, no coverage guarantee. Close to (i) and (iv).
- **Visual RAG** — Bonomo & Bianco. arXiv:2501.10834, 2025. `bonomo2025visualrag`. Retrieved labelled
  demonstrations are given for in-context learning, with no fine-tuning. *Diff:* training-free, large MLLMs, no candidate list or sets.
- **TUNA** — Qi, Zhao, Wei, Li. EMNLP 2024. `qi2024tuna`. Retrieved object tags (names, attributes) are used in
  visual instruction tuning. *Diff:* general tags, not a diagnosis list. No renaming and no novel-category protocol.
- **RAP** — Hao, Han, Li, Li, Yue. CVPR 2025. `hao2025rap`. A key-value memory of user concepts. The MLLM is trained to use
  retrieved concepts, and concepts are edited by updating the database.
  **Yo'LLaVA** (Nguyen et al., NeurIPS 2024, `nguyen2024yollava`) and **MyVLM** (Alaluf et al., ECCV 2024,
  `alaluf2024myvlm`) learn per-concept tokens or heads. *Diff:* these are personal instances, not a fine-grained diagnosis
  vocabulary. RAP is the precedent for "add a concept by storing it".
- **RAFT** — Zhang, Patil, Jain, Shen, Zaharia, Stoica, Gonzalez. arXiv:2403.10131, 2024. `zhang2024raft`. The model is
  fine-tuned with retrieved documents that include distractors. *Diff:* text-only. Our plan-13 RAFT-on-cases baseline
  failed because the cases rarely name the disease.
- **RA-VQA** — Lin & Byrne. EMNLP 2022. `lin2022ravqa`. Retriever and generator are trained jointly for outside-knowledge VQA.
  This is the canonical multimodal RAG for VQA.

### (b) Counterfactual or renamed entities to force reading from context
- **Longpre et al.** "Entity-Based Knowledge Conflicts in Question Answering", EMNLP 2021, 7052–7063.
  `longpre2021entity`. The answer entity in the passage is substituted, and training on substituted data reduces
  reliance on memory. *Diff:* text QA with real entities as substitutes. CanDx renames inside a candidate list for a VLM,
  using fresh invented names.
- **KAFT** — Li, Rawat, Zaheer, Wang, Lukasik, Veit, Yu, Kumar. Findings ACL 2023, 1774–1793. `li2023kaft`.
  Counterfactual plus irrelevant contexts are added to SFT. *Diff:* text only, no retrieval list, no images.
- **DisentQA** — Neeman, Aharoni, Honovich, Choshen, Szpektor, Abend. ACL 2023, 10056–10070.
  `neeman2023disentqa`. Counterfactual augmentation trains the model to output both a contextual and a parametric answer.
- **Symbol tuning** — Wei et al. EMNLP 2023. `wei2023symbol`. Natural-language labels are replaced by arbitrary
  symbols, so the model must use the in-context mapping. **This is the closest idea to renaming (text).**
- **SymDPO** — Jia et al. CVPR 2025. `jia2025symdpo`. Answers in multimodal demonstrations are replaced by random
  symbols, so the LMM must link images to symbols. **This is the closest VLM analogue to (ii).** *Diff:* ICL demonstrations
  plus DPO, general benchmarks. Not a retrieved candidate list, and no new-category deployment.
- **Link-context learning** — Tai et al. CVPR 2024. `tai2024lcl`. Trains on ImageNet-900 support/query pairs and tests on
  invented ISEKAI concepts. Training uses real names (checked in the paper).
- **Frozen** — Tsimpoukelli et al. NeurIPS 2021. `tsimpoukelli2021frozen`. Early few-shot binding of new words to images.

### (c) Conformal sets for LLM/VLM decisions
- **KnowNo** — Ren et al. (14 authors). CoRL 2023, PMLR 229:661–682. `ren2023knowno`. The LLM writes 4 candidate plans
  plus "an option not listed here". Each is scored by its letter-token probability, and the nonconformity score is
  1 − p. A singleton set means act, a larger set means ask a human.
  **This has the same structure as CanDx step 4. It is the main threat for (iii).**
- **Conformal Language Modeling** — Quach et al. ICLR 2024. `quach2024clm`. Calibrated sampling and rejection give answer
  sets. This matches our "sampling-only pool" baseline.
- **Conformal factuality** — Mohri & Hashimoto. ICML 2024, PMLR 235:36029–36047. `mohri2024conformal`.
- **C-RAG** — Kang, Gürel, Yu, Song, Li. ICML 2024, PMLR 235:22963–23000. `kang2024crag`. Certifies the risk of RAG generation.
- **Conformal abstention** — Abbasi Yadkori et al. arXiv:2405.01563, 2024. `yadkori2024abstention`.
- **Conformal MCQA** — Kumar et al., arXiv:2305.18404 (ICML 2023 workshop), `kumar2023conformalmcqa`.
  **Benchmarking LLMs via UQ** — Ye et al., NeurIPS 2024, uses LAC and APS, `ye2024benchmarking`.
- **Conformal VQA / VLMs** — Kostumov et al. arXiv:2402.14418 (`kostumov2024uncertainty`) and Azad et al.
  arXiv:2509.13379 (`azad2025maybe`; LAC, APS) cover fixed MCQ options only. **CALCoDe** — Akhtar & Tanveer,
  arXiv:2607.28696, 2026 (`akhtar2026calcode`) adds conformal sets plus deferral to a frozen medical VLM. Its output is
  a single label, a set or a deferral, which is our three-way action.
- **Basics** — Sadinle, Lei, Wasserman, JASA 114(525):223–234, 2019 (`sadinle2019lac`, LAC). Angelopoulos &
  Bates, FnT ML 16(4), 2023 (`angelopoulos2023gentle`). Learn-then-Test, Angelopoulos et al., arXiv:2110.01052
  (`angelopoulos2021ltt`).

### (d) VLMs as classifiers; features
- **Zhang et al.** NeurIPS 2024 (`zhang2024whyvlm`). VLMs fall well behind CLIP on ImageNet. The class information is
  in the latent space, but decoding it needs class exposure in training. This supports "memory names beat the
  student's recall".
- **DINOv2** — Oquab et al. TMLR 2024. `oquab2024dinov2`.

### (e) Agriculture
- **Agri-LLaVA** (Wang et al., arXiv:2412.02158), **AgroGPT** (Awais et al., WACV 2025), **AgriCLIP** (Nawaz et al.,
  COLING 2025, 9630–9639), **CDDM** (Liu et al., ECCV 2024, LNCS 157–170), **AgMMU** (Gauba et al.,
  arXiv:2504.10568; the v2 title drops "and Reasoning"), **PlantExpertVQA** (formerly PlantVillageVQA; Sakib et al.,
  arXiv:2508.17117), **LLMI-CDP** (Wang et al., Sci. Rep. 15:21959, 2025), **Farm-LightSeek** (Jiang et al., IEEE
  IoT Mag. 2025). All of these fine-tune or benchmark VLMs on a closed label set. None adds categories after training.
- **MACE** — Roy, Ganguly, Arshad, Bhattacharya, Sarkar. arXiv:2611.28573, Nov 2026. `roy2026mace`. A training-free memory
  of LLM-written captions with disease labels for a frozen Claude model. **Retrieved labels give most of the gain**
  (42.8→62.2% in-distribution). *Diff:* frozen API model, text memory, no training, no unseen-category or coverage evaluation.
  **This is the closest agricultural threat. It independently confirms our "names from the memory" finding.**
- **Agri-MRAG** — Liu, Lei, Zhang. arXiv:2611.18771, Nov 2026. `liu2026agrimrag`. Retrieved agricultural knowledge is
  turned into LoRA adapters, with a perplexity router. No candidate lists and no new diseases.
- **Snap'n Diagnose** — Wei, Chen, Yu. MMAsia 2024. `wei2024snap`. A CLIP image/text retrieval system that returns similar
  disease images as candidate diagnoses. There is no VLM answer.
- **Conformal prediction in agriculture**: no work found on plant-disease classification. The nearest is cauliflower
  harvest readiness (ICCVW 2023, snippet only, not cited).

### (f) Incremental / open world
- **FSCIL** — Tao et al. CVPR 2020 (`tao2020fscil`). **Open world recognition** — Bendale & Boult, CVPR 2015, 1893–1902
  (`bendale2015openworld`).

## Novelty verdict

**Each component has close prior work. The combination and the setting appear new (searched 2026-12-10).**

- **(i) Candidate-name lists for small VLMs.** RAR (top-5 names, fine-tuned ranking), DeepTaxon (top-k species with
  exemplars, SFT+RL), TUNA (retrieved tags), MACE (retrieved disease labels, agriculture), Visual RAG.
  *Not new as an idea.* Say "we adopt the retrieve-then-choose design of RAR".
- **(ii) Fictitious-name renaming to teach selection from a list.** Symbol tuning, SymDPO (random symbols, multimodal),
  RAR (label shuffling), Longpre/KAFT/DisentQA (counterfactual contexts). I found no paper that renames the true category
  with a fresh invented name in the question, answer, candidate line and case lines together, to train selection from a
  retrieved list. *Claim it as a new training recipe that adapts entity substitution and symbol tuning. Do not claim a
  new principle.* It is only a contribution if ρ=0.5 beats ρ=0 (secondary a). Plan-13 CCT failed, so prepare the
  "negative" framing too.
- **(iii) Conformal differential sets from an image memory.** KnowNo (same scoring, same LAC rule, same singleton/ask
  rule, plus a "not listed" option), CALCoDe (single/set/defer for a medical VLM), Conformal LM (sampled pools), and conformal
  VQA benchmarks. *The conformal method is not new.* What is new: the pool comes from an updatable image memory plus the
  student's answer, a retrieval miss counts as +∞, and coverage is measured on categories added after calibration.
  Coverage on novel categories is **not guaranteed**, because exchangeability breaks. Report it as empirical. Do not write
  "certified" for novel categories.
- **(iv) Adding new plant diseases by storing photos.** MACE (frozen Claude, held-out collections but no held-out
  categories), Snap'n Diagnose (retrieval only), RAP/DeepTaxon (other domains). I found no paper with a ≤1B agricultural VLM
  and a held-out-category protocol. *Safe with "to our knowledge"*, citing MACE and the search date.

**Safe claims:** (1) An evidence-based diagnosis: on VQA-Bench, a 0.9B student's own identification (37–44%) is below the
top-1 category of a frozen DINOv2 memory (53–63%). This is consistent with Zhang et al. 2024 and MACE. (2) A
pre-registered held-out-category protocol for agricultural VLMs. (3) Training a ≤1B VLM to choose from memory
candidates, with an ablation that isolates renaming.
**Soften:** "novel counterfactual training" becomes "a renaming variant of entity substitution/symbol tuning applied to
candidate lists". "Certified differential diagnosis" becomes "split-conformal (LAC) differential with coverage guaranteed
on seen categories and measured on new ones". Avoid "first retrieval-augmented agricultural VLM", because MACE and
Agri-MRAG exist.
**Phrasing against "RAR/KnowNo applied to agriculture":** Present the paper as answering *when and why* memory-supplied
names help a tiny VLM. State what is new relative to each: RAR ranks for classification with a large MLLM and is never
tested on categories absent at training. KnowNo's options come from the LLM itself. Our options come from an expert-editable
memory, so the set can contain a disease the model never saw in training. Then show this with the novel-fold results.
Name RAR and KnowNo in the introduction yourself.

## Suggested related-work text

**Retrieval of candidate labels.** Generative VLMs recognise fine-grained categories worse than contrastive models,
although the information is present in their features [zhang2024whyvlm]. Retrieval can supply what the weights lack.
RAR retrieves the top-k class names with CLIP and fine-tunes an MLLM to rank them [liu2024rar]. Visual RAG and
DeepTaxon give retrieved labelled examples to large MLLMs [bonomo2025visualrag, wang2026deeptaxon]. TUNA adds retrieved
tags during instruction tuning [qi2024tuna]. RAP adds personal concepts by editing a retrieval database
[hao2025rap], unlike learned concept tokens [nguyen2024yollava, alaluf2024myvlm]. RAFT trains on retrieved documents with
distractors [zhang2024raft]. We use the retrieve-then-choose design for a 0.9B model and test it on categories never seen in training.

**Training models to read the context.** Models often ignore context that conflicts with their memory. Longpre et al.
substitute answer entities to expose and reduce this [longpre2021entity]. KAFT and DisentQA add counterfactual contexts
during fine-tuning [li2023kaft, neeman2023disentqa]. Symbol tuning replaces labels with arbitrary symbols
[wei2023symbol]. SymDPO does the same for multimodal demonstrations [jia2025symdpo]. Link-context learning tests on
invented concepts but trains on real names [tai2024lcl]. Our renaming applies fresh invented names to a retrieved
candidate list, so a correct answer must come from the list.

**Conformal sets and deferral.** Split-conformal prediction gives sets with finite-sample coverage
[angelopoulos2023gentle]. LAC sets are the smallest under this guarantee [sadinle2019lac]. KnowNo builds such sets over
LLM-generated options and asks a human when the set is not a singleton [ren2023knowno]. Related work calibrates sampled
generations, factuality, abstention and RAG risk [quach2024clm, mohri2024conformal, yadkori2024abstention, kang2024crag].
For VLMs, conformal sets have mainly benchmarked multiple-choice uncertainty [kostumov2024uncertainty, azad2025maybe].
CALCoDe adds deferral for medical VLMs [akhtar2026calcode]. Our candidates come from an editable image memory. We
therefore also measure coverage on categories added after calibration.

(Agriculture paragraph, if needed: Agri-LLaVA, AgroGPT, AgriCLIP, CDDM, AgMMU, PlantExpertVQA, LLMI-CDP and
Farm-LightSeek train or test on fixed label sets [...]. MACE and Agri-MRAG add retrieval for large or frozen
models [roy2026mace, liu2026agrimrag]. None tests diseases added after training.)

## Open-world coverage (added 2026-12-10)

Claim checked: coverage is guaranteed for diseases the model never saw in training. Calibration uses *other*
held-out categories under category-level exchangeability. An editable photo memory extends the label space, and a
NONE option is scored by memory familiarity. All pages were opened, and the Fisch et al. PDF was read for its setup.
I found no 2023 "open-set conformal" paper by Wang. The open-set paper that does exist is Xie et al. 2025.

- **Fisch, Schuster, Jaakkola, Barzilay**, "Few-Shot Conformal Prediction with Auxiliary Tasks", ICML 2021, PMLR
  139:3329–3339 (`fisch2021fewshot`). **Closest.** Tasks T1..Tt+1 are assumed exchangeable. The nonconformity score and
  quantile are meta-learned and calibrated on auxiliary tasks. Coverage holds as "task validity" for a new task with
  only k labelled examples. Experiments include few-shot image classification on novel classes. *This already gives
  coverage for new classes by calibrating on other classes.*
- **Dunn, Wasserman, Ramdas**, "Distribution-Free Prediction Sets for Two-Layer Hierarchical Models", JASA
  118(544):2491–2502, 2023 (`dunn2023twolayer`). Groups' distributions are drawn i.i.d. They give finite-sample sets for
  an observation from a **new group** (single or repeated subsampling, double conformal). This is the statistical basis
  for category-level exchangeability.
- **Xie, Zhou, Liang, Favaro, Sesia**, "Conformal Inference for Open-Set and Imbalanced Classification", arXiv:2510.13037
  (`xie2025openset`). Good-Turing conformal p-values test whether a label is unseen. A "joker" in the set stands for every
  new label. *This is the closest precedent for our NONE option.* Theirs abstains from naming the new class; ours
  names it from the memory.
- **Silva-Rodríguez, Ben Ayed, Dolz**, "Conformal Prediction for Zero-Shot Models", CVPR 2025
  (`silvarodriguez2025zeroshot`). Split conformal for CLIP-style zero-shot models, with a small labelled calibration set
  from the downstream task, plus transductive Conf-OT. *The calibration labels come from the target task (per the
  abstract), not from other classes.*
- **Ding, Angelopoulos, Bates, Jordan, Tibshirani**, "Class-Conditional Conformal Prediction with Many Classes",
  NeurIPS 2023 (`ding2023classconditional`). Clusters classes with similar score distributions, for rare classes. It is
  relevant to per-category coverage, but every class needs calibration data.
- **KnowNo** (`ren2023knowno`) has an "option not listed here" choice, scored by the LLM's own token probability.
  It has no category-level calibration.
- **Conformal retrieval-augmented classification:** nothing found beyond C-RAG (`kang2024crag`), which bounds
  generation risk, not class-set coverage for new labels.

**Verdict.** The *principle* is not new. Fisch et al. (tasks exchangeable) and Dunn et al. (new group) already give
coverage for unseen tasks or groups by calibrating on others. "Guaranteed for never-trained diseases" is therefore a
known result, applied here. What appears new (searched 2026-12-10) is the setting:
1. a generative retrieval-augmented VLM, where the label set at test time comes from an expert-editable memory;
2. units are categories held out from *training*, not few-shot episodes;
3. a NONE option scored by memory familiarity inside the set.

Safe wording: "Following the task-exchangeability argument of Fisch et al. [fisch2021fewshot] and the two-layer
construction of Dunn et al. [dunn2023twolayer], we calibrate on held-out categories. Coverage then holds on average
over new categories drawn like the calibration categories. It does not hold for each new disease."

**Must state:**
- The guarantee is marginal over categories. It is not conditional on a given new disease (cf. Ding et al.).
- It needs exchangeability between calibration folds and future diseases. A truly unusual new pest breaks it.
- With 5 folds, the number of calibration *categories* (~20 per fold) controls how loose the guarantee is. Use the
  finite-sample correction at category level (Dunn subsampling) or report it as approximate.
- If any threshold or NONE score is tuned on the same folds, a separate calibration split is needed.
