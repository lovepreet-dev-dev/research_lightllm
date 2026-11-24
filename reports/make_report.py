"""Build the short progress report as .docx and .pdf from one content list.

Run from the repo root (needs python-docx + reportlab, e.g. in a throwaway venv):
    python reports/make_report.py reports/Progress_Report_H100_Experiments
"""
import sys
from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, ListFlowable, ListItem

OUT = sys.argv[1]

TITLE = "Progress Report: What We Did, Why, What We Achieved, and Readiness"
SUBTITLE = ("M.Tech Thesis: Developing a Lightweight LLM Framework with Cross-Modal Adaptive Monitoring "
            "for Plant Disease Detection\n"
            "Lovepreet, NIT Jalandhar · November 2026 · Summary report (a detailed report will follow)")

# Content: ("h", text) heading, ("p", text) paragraph, ("b", [items]) bullets, ("t", rows) table
FIG = "reports/figs/"  # PNGs rendered from agrivlm/paper/generated/fig_*.pdf
C = [
("h", "1. The idea in one paragraph"),
("p", "Farmers need quick answers to questions like “What disease is on this leaf and what should I spray?”. "
      "Large AI models that look at a photo and answer in words (vision-language models) can do this, but they "
      "are big (8 billion parameters, about 16 GB of memory) and need an expensive GPU. Our goal was to build a "
      "<b>small model (0.9 billion parameters, under 2 GB)</b> that can run on a cheap machine or even a CPU, "
      "keep most of the quality of the big model, and <b>know when it is unsure</b> so that only the hard "
      "questions are sent to the big model."),

("p", "<b>How the final system works (simple view):</b>"),
("t", [
  ["Stage", "What happens"],
  ["1. Farmer asks", "Uploads a leaf/crop photo and types a question."],
  ["2. Small model answers", "The 0.9 B student model answers on a cheap device or CPU."],
  ["3. Self-check", "The student gives a confidence score for its own answer."],
  ["4. Decide", "Confident → answer shown immediately. Not confident → question sent to the big 8.3 B teacher."],
  ["5. Result", "Near big-model quality, while the big model handles only about 30% of questions."],
]),
("h", "2. Where and how we ran it"),
("b", [
  "All training and testing ran on the <b>NIT Jalandhar HPC cluster</b>, on an <b>NVIDIA H100 GPU</b> "
  "(we get one MIG slice of about 40 GB). Jobs are submitted through the PBS queue system; the Mac is only "
  "used for writing code and the paper.",
  "We wrote job scripts that automatically pick a free GPU slice, wait if the GPU is busy, and resume a job "
  "if it stops halfway, so long runs (up to 47 hours) finish safely.",
  "Dataset: <b>Agri-LLaVA VQA-Bench</b> — plant photos with questions and answers covering 102 disease/pest "
  "categories. Test set = 429 questions (206 yes/no or short “closed” questions, 223 free-text “open” questions). "
  "A second benchmark, <b>AgMMU</b> (771 multiple-choice questions), checks how well the model works on new data.",
  "Rules we followed for paper-level honesty: every main result is repeated with <b>3 random seeds</b>, "
  "differences are checked with a statistical test (paired bootstrap), and failed ideas are reported too. "
  "In the follow-up experiments, settings were chosen on a separate validation split, not on the test set; "
  "the one earlier decision that was informed by test results (adding on-policy distillation) is openly "
  "stated in the paper.",
]),

("h", "3. What we did, step by step (paper 1)"),
("p", "This section explains paper 1 from the ground up. For every step we say <b>what we did</b>, <b>why</b>, "
      "<b>what we achieved</b>, and <b>how it compares</b> with published work or with simple baselines."),

("p", "<b>Step 0 — The starting point (our base paper).</b>"),
("b", [
  "<b>What:</b> We studied Farm-LightSeek (IEEE Internet of Things Magazine, 2025), the closest published work. "
  "It shrinks a farm question-answering model to about 1 billion parameters so that it can run on farm devices.",
  "<b>Why:</b> to know exactly what is already solved and what is not.",
  "<b>What we found:</b> on the Agri-LLaVA benchmark it scores 85.9% on yes/no questions but only 28.7 F1 on free-text "
  "answers (worse than the 7-billion-parameter Agri-LLaVA, 30.8). It reports no memory or speed numbers and has no way "
  "to know when its answer is wrong. These three gaps became our targets.",
]),

("p", "<b>Step 1 — Data and how answers are scored.</b>"),
("b", [
  "<b>What:</b> We used the public Agri-LLaVA data: 1,839 training questions on 385 plant photos (102 pest/disease "
  "categories) plus 29,273 turns of farmer–expert style conversations, and the official test set of 429 questions on "
  "97 different photos. Yes/no (“closed”) answers are scored as correct or wrong; free-text (“open”) answers are scored "
  "by word overlap with the expert answer (F1, 0–100). We used the benchmark’s own scoring code without changes.",
  "<b>Why:</b> using the same test set and the same scoring code as earlier papers makes our numbers directly comparable.",
  "<b>Achieved:</b> a fair, repeatable test bed; no test photo appears in training.",
]),

("p", "<b>Step 2 — Building a reliable pipeline on the college H100.</b>"),
("b", [
  "<b>What:</b> We wrote the training and testing code and job scripts for the HPC cluster: they pick a free GPU slice, "
  "wait when all slices are busy, skip work that is already finished and resume long jobs. We also found and fixed "
  "several hidden problems (for example, one model silently used very large images and ran out of memory; another "
  "padded its inputs on the wrong side, which would have trained it on the wrong words).",
  "<b>Why:</b> without a reliable pipeline, multi-day experiments and repeated runs (seeds) are impossible.",
  "<b>Achieved:</b> about 68 GPU-hours of training for the main experiments ran without manual restarts, and every "
  "number in the paper can be regenerated from saved files with one script.",
]),

("p", "<b>Step 3 — Baselines without training (zero-shot).</b>"),
("b", [
  "<b>What:</b> We asked three ready-made models (0.9 B, 3.8 B and 8.3 B parameters) to answer the test questions "
  "without any farm training.",
  "<b>Why:</b> to measure the starting point and prove that later gains come from our training, not from the models.",
  "<b>Achieved:</b> all three are weak on free-text answers (10.5–11.2 F1) even though their yes/no accuracy is 74–79%. "
  "They know general botany but not the expert names of pests and diseases.",
]),

("p", "<b>Step 4 — The big “teacher” model.</b>"),
("b", [
  "<b>What:</b> We trained the 8.3 B Qwen2.5-VL-7B model on the farm data with LoRA (only a small add-on part is "
  "trained; about 6 hours on the H100).",
  "<b>Why:</b> the final system needs a strong “cloud expert” for hard questions, and distillation needs a teacher.",
  "<b>Achieved:</b> <b>92.2% yes/no accuracy and 47.9 open F1</b>.",
  "<b>Compared with others:</b> this is higher than every system in the base paper’s comparison table (best there: "
  "89.3% and 30.8 F1 for Agri-LLaVA-7B), i.e. +17 F1 on free-text answers.",
]),

("p", "<b>Step 5 — The small “student” model (the main lightweight model).</b>"),
("b", [
  "<b>What:</b> We fully trained InternVL3-1B (0.9 B parameters) on the same data. Its language part is the same "
  "Qwen2.5-0.5B used by Farm-LightSeek, so the comparison is fair. Repeated with 3 random seeds.",
  "<b>Why:</b> the thesis goal is a model small enough for cheap hardware.",
  "<b>Achieved:</b> <b>87.7 ± 1.5% yes/no and 41.8 ± 1.0 open F1</b>.",
  "<b>Compared with others:</b> +13.1 F1 over Farm-LightSeek (41.8 vs 28.7, about 46% better) and +11.0 over the 7 B "
  "Agri-LLaVA, with similar yes/no accuracy (85.9% and 89.3%). Also better than Qwen-VL-Chat 7B (84.5 / 30.2), "
  "Mini-Gemini 2B (81.1 / 27.3) and TinyLLaVA 2.7B (77.5 / 22.1) as reported in the base paper.",
]),

("p", "<b>Step 6 — Knowledge distillation (can the big model teach the small one?).</b>"),
("b", [
  "<b>What:</b> Distillation trains the student to copy the teacher’s full answer probabilities, not only the correct "
  "words. We tested 8 versions (four different loss functions — forward, reverse and two “skew” KL divergences — each "
  "with and without extra weight on rare diseases), plus “on-policy” distillation, where the student writes its own "
  "answers and the teacher corrects them. To make this fit in one 40 GB GPU slice, we stored the teacher’s top-64 "
  "predictions for every training word once (98.3% of its probability mass, 401 MB). We also trained a normal "
  "student for twice as many steps, so that any gain could not be explained by extra training.",
  "<b>Why:</b> distillation is the main compression idea in our base paper and in the synopsis; we had to test it fairly.",
  "<b>Achieved (full data):</b> no version was significantly better than normal training. Our planned version (reverse "
  "KL + rare-class weights) was even significantly worse on yes/no questions (85.3% vs 87.7%, p = 0.005). On-policy "
  "distillation gave the best student scores (88.2% / 42.2) but not significantly better.",
  "<b>Achieved (less data):</b> when 20% of the disease categories were removed from training, on-policy "
  "distillation clearly helped on the remaining ones: 83.3% → 89.1% yes/no (p < 0.001) and 40.7 → 44.3 F1 (p = 0.013), "
  "over 3 seeds. Its gains are also larger for rare diseases (correlation −0.28, p = 0.01). With only 10% of the "
  "training images it did not help, because the teacher itself became weak (30.0 F1).",
  "<b>Why this is significant:</b> it corrects a common belief (“distillation always helps small models”) with a "
  "careful, repeated study, and shows when it actually helps: when labelled data is limited but the teacher is strong.",
]),

("p", "<b>Step 7 — Confidence and escalation (“knowing when to ask”).</b>"),
("b", [
  "<b>What:</b> While answering, the student already produces a probability for each word it writes. We turned these "
  "into a confidence score (for yes/no questions: how sure it is between “yes” and “no”; for free-text: the average "
  "word probability). Questions with low confidence are sent (“escalated”) to the big teacher. The confidence "
  "threshold is fixed on one half of the test photos and checked on the other half (repeated 20 times × 3 seeds).",
  "<b>Why:</b> a small model will always make some mistakes; a safe farm assistant must know which answers to trust. "
  "This is the adaptive-monitoring part of the thesis.",
  "<b>Achieved:</b> confidence spots wrong answers with <b>AUROC 0.86–0.89</b> (0.5 = guessing, 1.0 = perfect). "
  "Escalating 10%, 20% and 30% of questions raises the combined score to 66.0, 67.5 and 68.4, against 64.9, 65.4 "
  "and 65.9 for escalating random questions; the teacher alone scores 69.5. At 30% the system is <b>statistically "
  "equal to the teacher</b> and recovers about 84% of the gap between student and teacher (random choice recovers 30%).",
  "<b>Also tested:</b> a trained “router” using more signals was not better than this free confidence score (68.0 vs "
  "68.4) — so the simple method is enough. <b>Limitation found:</b> confidence does not detect diseases the model never "
  "saw in training (AUROC ≈ 0.5); this is reported openly and is a topic for the next paper.",
]),

("p", "<b>Step 8 — Cost and speed.</b>"),
("b", [
  "<b>What:</b> We measured memory and time per question for the student and the teacher, on the GPU slice and on "
  "4 CPU cores without a GPU, including 4-bit and 8-bit compressed versions and fewer image tiles.",
  "<b>Why:</b> “lightweight” has to be shown with real numbers; the base paper gave none.",
  "<b>Achieved:</b> the student needs <b>1.9 GB</b> of GPU memory (<b>1.0 GB</b> in 4-bit) vs <b>15.6 GB</b> for the "
  "teacher — 8 to 15 times less. On 4 CPU cores it needs 11.8 s per question; using one image tile instead of four "
  "brings this to <b>5.3 s</b> with almost no loss (88.3% / 42.3). 8-bit compression is faster (1.8 s) but loses 5–10 "
  "points, so we do not recommend it.",
]),

("p", "<b>Step 9 — Trying to make the student stronger (checked properly).</b>"),
("b", [
  "<b>What:</b> We tested four variants (more image tiles, and letting the image encoder learn too). This time we kept "
  "15% of the training photos aside as a validation set and chose the best variant there, never on the test set.",
  "<b>Achieved:</b> the best variant gained +5.3 F1 on validation, but with 3 seeds on the test set the gain disappeared "
  "(42.6 vs 41.8, p = 0.42). <b>Why it matters:</b> it shows that small single-run improvements are often luck, and that "
  "our main result is already close to what this model can reach with this data.",
]),

("p", "<b>Step 10 — Testing on a second benchmark (AgMMU) and discovering “forgetting”.</b>"),
("b", [
  "<b>What:</b> We tested all models, without further training, on AgMMU: 771 multiple-choice questions taken from "
  "real conversations between growers and agricultural extension experts in the USA.",
  "<b>Why:</b> one benchmark is not enough; a real assistant meets new kinds of questions.",
  "<b>Achieved:</b> the original small model answers 63.8% correctly, but after our farm training only 46–51% — the "
  "student <b>forgot</b> part of its general knowledge (p < 0.001). The big teacher, trained with LoRA, did not forget "
  "(79.8% vs 79.6%). Escalation still works on this new benchmark (59.7% vs 56.3% for random at 30%), but confidence is "
  "a weaker signal there (AUROC 0.68).",
]),

("p", "<b>Step 11 — Fixing forgetting and building the final system.</b>"),
("b", [
  "<b>What:</b> WiSE-FT mixes the weights of the original model and the trained model (no extra training needed). We "
  "tested mixing ratios 25/50/75% with 3 seeds, compared it with training the student by LoRA, and tested the complete "
  "system (mixed student on the device + 30% escalation) on both benchmarks.",
  "<b>Achieved:</b> with a 50/50 mix the student keeps <b>88.3%</b> yes/no accuracy and <b>37.4</b> open F1 (still far "
  "above the published 28.7 and 30.8) while AgMMU recovers to <b>62.3%</b> (original: 63.8%). LoRA training of the "
  "student forgets less than full training (59.9%) but also learns less (38.1 F1), so the mix is the better choice. "
  "The complete system closes 73% of the student–teacher gap on Agri-LLaVA and 59% on AgMMU with 30% escalation.",
  "<b>Why it matters:</b> one 0.9 B model that is both specialised and still general — a practical recipe others can reuse.",
]),

("p", "<b>Step 12 — An independent AI judge for free-text answers.</b>"),
("b", [
  "<b>What:</b> Word overlap can mark a correct answer wrong if it uses different words (e.g. a scientific name instead "
  "of a common name). We let a different, independent model (phi-4, 14.7 B, from another company’s model family) judge "
  "every free-text answer as correct or not. We first checked the judge: it accepts the expert answer itself 98.2% of "
  "the time and wrong answers only 2.7% of the time.",
  "<b>Achieved:</b> every conclusion stays the same. Under the judge, on-policy distillation scores 45.6 vs 42.5 for "
  "normal training (p = 0.09) and the teacher stays best (51.6).",
]),

("p", "<b>Step 13 — Writing the paper.</b>"),
("b", [
  "<b>What:</b> We wrote an 8-page IEEE conference paper, with an anonymous version for review and a named version. "
  "All tables and figures are produced automatically from the saved results, so the text and the numbers cannot drift "
  "apart. Limitations and failed ideas are reported honestly.",
]),

("h", "4. What the final paper contains"),
("p", "<b>Title:</b> “Know When to Ask: A Sub-1B Vision–Language Model with Confidence-Routed Cloud Escalation for "
      "Agricultural Pest and Disease Question Answering”. 8 pages (IEEE conference format), 11 tables, 4 figures, "
      "29 references; anonymous submission PDF and named camera-ready PDF."),
("t", [
  ["Part of the paper", "What it contains"],
  ["Abstract (205 words)", "Problem, setup, the four main findings, limitations."],
  ["I. Introduction", "Why small farm AI models matter; the base paper and its gaps; four research questions "
   "(how good can a 0.9 B model be; does distillation help; can it know when to ask; does it forget); four contributions."],
  ["II. Related work", "Agricultural vision-language models; distillation of language models; confidence-based "
   "selective answering and model cascades; robust fine-tuning and AI judges."],
  ["III. Method (Fig. 1)", "The two models; normal training; the distillation losses, teacher cache and rare-class "
   "weights; on-policy distillation; confidence scores and escalation rule. Fig. 1 shows the full system."],
  ["IV. Experimental setup", "Data, scoring, seeds and statistics, training settings, compute used."],
  ["V-A. Strong small baseline (Table I)", "Main results table: published systems, zero-shot models, teacher, student and all distillation variants with p-values."],
  ["V-B. Does distillation help? (Table II, Fig. 2)", "Full-data result, held-out-category result, gain vs. rarity of disease."],
  ["V-C. Knowing when to ask (Tables III–IV, Fig. 3)", "Confidence quality and the escalation results."],
  ["V-D. Deployment cost (Table V)", "Memory and speed on GPU and CPU."],
  ["V-E. Second benchmark (Tables VI–IX, Fig. 4)", "AgMMU transfer, forgetting, WiSE-FT, LoRA comparison, final deployed system."],
  ["V-F. AI judge (Table X)", "Independent re-scoring of free-text answers."],
  ["V-G. Additional analyses (Table XI)", "Stronger-student attempt, learned router, CPU speed-ups."],
  ["VI. Discussion and limitations", "Small test set, one decision informed by test results, held-out caveat, data "
   "licences and reproducibility, forgetting."],
  ["VII. Conclusion", "Main take-aways and open problems (new-disease detection, faster CPU inference)."],
]),
("h", "5. Main results at a glance"),
("t", [
  ["Model / system", "Size", "Closed acc. (%)", "Open F1"],
  ["Small model, no training (zero-shot)", "0.9 B", "75.2", "10.5"],
  ["Farm-LightSeek (published)", "≈1 B", "85.9", "28.7"],
  ["Agri-LLaVA-7B (published)", "7 B", "89.3", "30.8"],
  ["Our small student (fine-tuned)", "0.9 B", "87.7", "41.8"],
  ["Our distilled student + WiSE-FT (forgets less)", "0.9 B", "88.3", "37.4"],
  ["Our big teacher", "8.3 B", "92.2", "47.9"],
]),
("p", "<font size=9>Closed accuracy = % of yes/no and short questions answered correctly. Open F1 = word overlap "
      "with the reference answer for free-text questions (0–100, higher is better).</font>"),
("t", [
  ["Other key findings", "Value"],
  ["Student confidence detects its own mistakes (AUROC)", "0.88"],
  ["Student + 30% escalation vs. teacher alone (combined score)", "68.4 vs 69.5 (not significantly different)"],
  ["Memory: student vs. teacher", "1.9 GB vs 15.6 GB"],
  ["CPU speed of student (4 cores, 1 image tile)", "≈ 5 s / question"],
  ["AgMMU: before → after fine-tuning → with WiSE-FT", "63.8% → 46–51% → 62.3%"],
]),

("f", (FIG+"fig_cascade.png", "Figure 1. Adaptive monitoring: sending the least-confident questions to the big teacher. "
  "With about 30% of questions escalated (x = 0.3), the combined system (blue/orange) almost reaches the teacher "
  "alone (red line) and is far better than escalating at random (grey dashed).")),
("f", (FIG+"fig_wise.png", "Figure 2. WiSE-FT fixes forgetting. α = 0 is the original model, α = 1 the fully fine-tuned one. "
  "At α = 0.5 the model keeps most of its farm-task quality (x-axis) and recovers most of its general knowledge on AgMMU "
  "(y-axis). Seed 0 shown; the numbers in the text are 3-seed averages.")),
("h", "6. Why this matters (significance)"),
("b", [
  "<b>Cheap and local:</b> a model 9× smaller than the teacher gives much better free-text answers than "
  "published farm AI systems and can run on 4 CPU cores in about 5 seconds — useful for rural areas with no "
  "GPU and weak internet.",
  "<b>Knows when it doesn’t know:</b> the confidence check makes the system safe to deploy — easy questions "
  "are answered locally, hard ones go to the big model, giving near-teacher quality at a fraction of the cost. "
  "This is the “adaptive monitoring” contribution of the thesis.",
  "<b>Forgets much less:</b> the WiSE-FT fix keeps the model useful on new kinds of questions, not only on the "
  "training dataset, at a small cost in free-text quality.",
  "<b>Honest negative result:</b> we showed that the popular idea “distillation always helps small models” is "
  "not true here when enough data exists; it helps when part of the data is missing but the teacher is still "
  "strong. This saves other researchers time.",
  "<b>Reproducible:</b> 3 seeds, statistical tests, an independent AI judge, and scripts that rebuild every number.",
]),

("h", "7. Ideas that did not help (also reported)"),
("b", [
  "Bigger image resolution / unfreezing the vision part: better on validation, no gain on test.",
  "A learned router for escalation: no better than the simple confidence rule.",
  "8-bit CPU compression: about 3× faster but loses 5–10 points, so not recommended.",
  "Training the student with LoRA: forgets less but learns less than full training + WiSE-FT.",
  "Distillation with very little data (10% of images): no gain, because the teacher is also weak then.",
  "Confidence does not work for completely unseen disease categories (AUROC ≈ 0.5) — an open problem for "
  "the next paper.",
]),

("h", "8. Are we ready to submit? (honest assessment)"),
("p", "<b>Research paper — ready for submission after a supervisor review.</b> The paper is complete "
      "(8 pages, IEEE conference format, anonymous and named versions). Every main claim is repeated with "
      "3 seeds, tested statistically, checked on a second benchmark and confirmed by an independent judge, and "
      "the limitations are written openly. In our judgement it is at the level of a good IEEE conference or a "
      "focused workshop (for example, agriculture/plant-phenotyping workshops at computer-vision conferences, "
      "IoT/edge-AI conferences), or a journal such as Computers and Electronics in Agriculture after extension. "
      "It is <b>not</b> yet at the level of top AI conferences, mainly because of the points below."),
("t", [
  ["What a reviewer may criticise", "How serious", "What can be done"],
  ["Training uses one benchmark family; its test set is small (429 questions)", "Medium",
   "Already partly addressed (AgMMU transfer, 3 seeds, statistics); stated as a limitation"],
  ["One design decision (adding on-policy distillation) was made after seeing test results", "Low–medium",
   "Openly disclosed; all later choices used a validation split"],
  ["“Edge” speed measured on server CPU cores, not on a real phone / Jetson / Raspberry Pi", "Medium",
   "Optional: measure on one real low-cost device (1–2 days of work)"],
  ["No farmer / agronomist checked the answers (only automatic scores and an AI judge)", "Low–medium",
   "Optional: an expert rates 100 sampled answers (small effort, strong evidence)"],
  ["The cross-modal part (images + sensor/weather data) is not in this paper", "Not a problem for this paper",
   "Planned as paper 2 (designed)"],
]),
("p", "<b>Thesis — not yet complete.</b> The thesis title has three parts. Two are done with strong evidence; "
      "the cross-modal part still needs experiments:"),
("t", [
  ["Part of the thesis title", "Status", "Evidence"],
  ["Lightweight LLM framework (small model, distillation, compression)", "Done",
   "Paper 1: 0.9 B student, 8 distillation variants, 4-bit memory, CPU speed"],
  ["Adaptive monitoring (knowing when to trust the small model)", "Mostly done",
   "Confidence AUROC 0.88, 30% escalation ≈ teacher; open gap: detecting new diseases"],
  ["Cross-modal (image + text + environment/sensor data, adaptive fusion)", "Not yet done",
   "Designed as paper 2: AgMMU questions + location + weather, adaptive fusion gate"],
]),
("p", "<b>Improvements we recommend, in order:</b> (1) supervisor reads the paper; fix author list and choose a "
      "venue; submit paper 1. (2) Run paper 2 (cross-modal fusion with weather/context) — needed so that the "
      "thesis matches its title; about 1–2 weeks once the HPC booking is renewed. (3) Optionally add a real "
      "edge-device timing and a small expert evaluation to strengthen paper 1 for a journal version. "
      "(4) Then write the thesis chapters from the two papers (the literature review is already done)."),
("h", "9. Current status and next steps"),
("t", [
  ["Item", "Status"],
  ["All planned experiments (main + 7 follow-ups)", "Done"],
  ["Conference paper (anonymous + camera-ready PDFs)", "Done"],
  ["Choose venue, confirm author list (supervisor, department), submit", "Pending (us)"],
  ["Renew HPC booking (expires every 15 days); copy last raw result files", "Pending"],
  ["Detailed thesis report", "Next"],
  ["Paper 2: image + context/weather fusion (needed for the thesis title)", "Designed, not started"],
  ["Paper 3: detecting new/unseen diseases; adaptive compute", "Designed, not started"],
]),
("h", "10. Simple glossary"),
("t", [
  ["Term", "Meaning in simple words"],
  ["Vision-language model (VLM)", "An AI model that looks at an image and answers questions about it in text."],
  ["Parameters (B = billion)", "The size of the model; more parameters = more memory and slower."],
  ["Fine-tuning / LoRA", "Training an existing model further on our farm data; LoRA trains only a small add-on part."],
  ["Teacher / student", "Teacher = big accurate model; student = small fast model we want to deploy."],
  ["Knowledge distillation (KD)", "Training the student to copy the teacher’s answer probabilities, not just the correct answer."],
  ["On-policy KD", "The student writes its own answers and the teacher scores/corrects them."],
  ["Confidence / AUROC", "How sure the model is; AUROC (0.5 = guessing, 1.0 = perfect) measures how well confidence spots mistakes."],
  ["Escalation", "Sending a question the student is unsure about to the teacher."],
  ["Catastrophic forgetting", "After specialised training, a model loses skills it had before."],
  ["WiSE-FT", "Averaging the weights of the original and fine-tuned models to keep both skills."],
  ["MIG slice (H100)", "One H100 GPU split into isolated parts; we use one part of about 40 GB."],
  ["Seeds / bootstrap test", "Repeating runs with different randomness and testing if differences are real, not luck."],
]),
]


def md_strip(s):
    import re
    return re.sub(r"<[^>]+>", "", s)


def add_runs(par, text, size=11):
    """Very small parser for <b>..</b> and <font size=9> tags."""
    import re
    sz = size
    if text.startswith("<font size=9>"):
        sz, text = 9, md_strip(text)
    parts = re.split(r"(<b>|</b>)", text)
    bold = False
    for part in parts:
        if part == "<b>":
            bold = True
        elif part == "</b>":
            bold = False
        elif part:
            r = par.add_run(part)
            r.bold = bold
            r.font.size = Pt(sz)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def build_docx(path):
    d = Document()
    for s in d.sections:
        s.top_margin = s.bottom_margin = Cm(2.2)
        s.left_margin = s.right_margin = Cm(2.3)
    st = d.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(5)
    t = d.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run(TITLE); r.bold = True; r.font.size = Pt(17); r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x3D)
    for line in SUBTITLE.split("\n"):
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = p.add_run(line); rr.font.size = Pt(10); rr.italic = True
    for kind, val in C:
        if kind == "h":
            h = d.add_heading(val, level=2)
            for r in h.runs:
                r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x3D); r.font.size = Pt(13)
        elif kind == "p":
            add_runs(d.add_paragraph(), val)
        elif kind == "b":
            for item in val:
                p = d.add_paragraph(style="List Bullet"); add_runs(p, item)
        elif kind == "f":
            p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(val[0], width=Cm(10.5))
            cp = d.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rr = cp.add_run(val[1]); rr.italic = True; rr.font.size = Pt(9)
        elif kind == "t":
            tb = d.add_table(rows=len(val), cols=len(val[0]))
            tb.style = "Table Grid"
            for i, row in enumerate(val):
                for j, txt in enumerate(row):
                    cell = tb.cell(i, j)
                    cell.text = ""
                    run = cell.paragraphs[0].add_run(txt)
                    run.font.size = Pt(10); run.bold = (i == 0)
                    if i == 0:
                        shade(cell, "D9EAD3")
            d.add_paragraph()
    d.save(path)


def build_pdf(path):
    green = colors.HexColor("#1F4E3D")
    body = ParagraphStyle("b", fontName="Helvetica", fontSize=10.5, leading=14.5, spaceAfter=5)
    h = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=green,
                       spaceBefore=10, spaceAfter=5, keepWithNext=1)
    title = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=17, leading=21, alignment=1, textColor=green)
    sub = ParagraphStyle("s", fontName="Helvetica-Oblique", fontSize=9.5, leading=13, alignment=1, spaceAfter=10)
    cellst = ParagraphStyle("c", fontName="Helvetica", fontSize=9.5, leading=12)
    cellh = ParagraphStyle("ch", parent=cellst, fontName="Helvetica-Bold")
    story = [Paragraph(TITLE, title), Spacer(1, 4)]
    for line in SUBTITLE.split("\n"):
        story.append(Paragraph(line, sub))
    for kind, val in C:
        if kind == "h":
            from reportlab.platypus import CondPageBreak
            story += [CondPageBreak(4 * cm), Paragraph(val, h)]
        elif kind == "p":
            story.append(Paragraph(val, body))
        elif kind == "b":
            story.append(ListFlowable([ListItem(Paragraph(i, body), leftIndent=12) for i in val],
                                      bulletType="bullet", start="•", leftIndent=12))
        elif kind == "f":
            from reportlab.platypus import Image, KeepTogether
            cap = ParagraphStyle("cap", parent=body, fontName="Helvetica-Oblique", fontSize=9, leading=12, alignment=1)
            story.append(KeepTogether([Spacer(1, 4), Image(val[0], width=10.5 * cm, height=10.5 * cm * 1080 / 1469),
                                       Paragraph(val[1], cap), Spacer(1, 6)]))
        elif kind == "t":
            ncol = len(val[0])
            W = 16.4 * cm
            if ncol == 3:
                widths = [W * 0.40, W * 0.18, W * 0.42]
            else:
                widths = [W * 0.55] + [W * 0.45 / (ncol - 1)] * (ncol - 1) if ncol > 2 else [W * 0.42, W * 0.58]
            rows = [[Paragraph(x, cellh if i == 0 else cellst) for x in r] for i, r in enumerate(val)]
            tb = Table(rows, colWidths=widths, repeatRows=1)
            tb.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAD3")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            from reportlab.platypus import KeepTogether
            story += [Spacer(1, 3), KeepTogether([tb]) if len(val) <= 8 else tb, Spacer(1, 8)]
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm,
                            topMargin=2.2 * cm, bottomMargin=2.2 * cm, title=TITLE, author="Lovepreet")

    def footer(c, d):
        c.setFont("Helvetica", 8.5); c.setFillColor(colors.grey)
        c.drawCentredString(A4[0] / 2, 1.2 * cm, f"Progress report · page {d.page}")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


build_docx(OUT + ".docx")
build_pdf(OUT + ".pdf")
print("done")
