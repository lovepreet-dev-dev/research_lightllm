"""Build the detailed work report (.docx + .pdf) from one content list.

Run from the repo root (needs python-docx + reportlab, e.g. in a throwaway venv):
    python reports/make_detailed_report.py reports/Detailed_Work_Report
Numbers come from agrivlm/paper/generated/ (tables, numbers.json) and docs/EXPERIMENT_LOG.md.
"""
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

OUT = sys.argv[1]
COMBINED = len(sys.argv) > 2 and sys.argv[2] == "combined"
sys.path.insert(0, "reports")
from report_extra import GUIDE_TO_PART1, add_concepts, add_f08, add_finetuning  # noqa: E402
FIG = "reports/figs/"

TITLE = "Complete Report: Concepts and Work" if COMBINED else "Detailed Work Report"
SUBTITLE = [
    ("Every concept we used, explained from the ground up, and everything we did, with all results"
     if COMBINED else
     "A lightweight vision-language model for plant pest and disease questions: everything we did, from the ground up"),
    "M.Tech thesis: Developing a Lightweight LLM Framework with Cross-Modal Adaptive Monitoring for Plant Disease Detection",
    "Lovepreet Sharma · Supervisor: Dr. Jaspal Kaur Saini · Dr B R Ambedkar National Institute of Technology Jalandhar · December 2026",
]

# Content list. Kinds:
#  ("part", text)            part title (starts a new page in the PDF)
#  ("h", text)               section heading        ("h3", text) sub-heading
#  ("p", text)               paragraph (<b>, <i> allowed)
#  ("b", [items])            bullet list
#  ("t", rows[, widths])     table, first row = header; widths = fractions summing to 1
#  ("f", png, caption, w_cm) figure
#  ("box", text)             shaded "in short" note
C = []
def part(t): C.append(("part", t))
def h(t): C.append(("h", t))
def h3(t): C.append(("h3", t))
def p(t): C.append(("p", t))
def b(*items): C.append(("b", list(items)))
def t(rows, widths=None): C.append(("t", rows, widths))
def f(png, cap, w=11.5): C.append(("f", FIG + png, cap, w))
def box(text): C.append(("box", text))

# ---------------------------------------------------------------------------------------------
if not COMBINED:
    part("How to read this report")
    p("This report explains, step by step and in plain language, all the practical work done for the first part "
      "of the thesis: what we built, how we ran it, every experiment, what came out, what went wrong and how it was "
      "fixed, and where the thesis stands now. It is written so that someone who knows the basic ideas can follow "
      "every decision without reading the code.")
    p("<b>Basics are not repeated here.</b> The general background was already written up in the earlier guide "
      "<i>literature/Lightweight_LLM_Guide_FINAL.docx</i> (September–October 2026). When this report uses an idea that is "
      "explained there, it points to the section, for example “see Guide C7”. The most useful sections are:")
    t([
        ["Idea", "Where it is explained in the old guide"],
        ["Why big models do not fit on small devices (memory = parameters × bytes)", "Guide C1, C20"],
        ["Knowledge distillation, teacher and student, soft targets", "Guide C3, C4"],
        ["Forward vs reverse KL for language models", "Guide C7 (and paper F4 MiniLLM, F5 DistiLLM)"],
        ["On-policy vs off-policy distillation", "Guide C8"],
        ["Quantization (4-bit, 8-bit)", "Guide C12"],
        ["LoRA and parameter-efficient fine-tuning", "Guide C14 (and paper F2)"],
        ["How a language model is made to see (encoder, connector, LLM)", "Guide C15, C16 (and paper F3 LLaVA)"],
        ["Datasets and metrics (accuracy, F1)", "Guide C21, C22"],
        ["Cross-modal fusion and adaptive monitoring", "Guide C24, C25"],
    ], [0.62, 0.38])
    p("A few ideas used in our work are <b>not</b> in the old guide (class-balanced weighting, confidence-based "
      "escalation, AUROC/AURC, WiSE-FT, LLM-as-judge, paired bootstrap, MIG GPU slices). They are explained in "
      "Part A, Section 3. A short glossary is at the end.")
    p("The shorter plain-language summary is <i>Progress_Report_H100_Experiments</i> (10 pages). This report is "
      "the detailed version of the same work. All numbers here are copied from the paper’s generated tables "
      "(<i>agrivlm/paper/generated/</i>) and the experiment log (<i>docs/EXPERIMENT_LOG.md</i>).")
else:
    part("How to read this report")
    p("This single file brings together everything needed to understand the first part of the thesis: <b>Part I</b> "
      "explains every concept the work uses, from the ground up (adapted from the earlier basics guide and limited to "
      "what we actually used); <b>Parts A–E</b> then describe what we built, how it was run, every experiment with its "
      "results, the problems we met, the paper, and where the thesis stands. Read Part I first if a term is unfamiliar; "
      "each concept section ends with a note on how it was used in our work.")
    p("All numbers are copied from the paper’s generated tables (<i>agrivlm/paper/generated/</i>), the follow-up "
      "outputs (<i>agrivlm/outputs/</i>) and the experiment log (<i>docs/EXPERIMENT_LOG.md</i>). A glossary is at the end.")
h("Contents")
C.append(("toc", None))
if COMBINED:
    add_concepts(part, h, h3, p, b, t, box)

# ---------------------------------------------------------------------------------------------
part("Part A — The starting point")
h("1. The thesis and what this first part covers")
p("The thesis title is <i>Developing a Lightweight LLM Framework with Cross-Modal Adaptive Monitoring for Plant "
  "Disease Detection</i>. It has two halves:")
b("<b>Lightweight:</b> a small model that can run on cheap farm hardware but still answers well.",
  "<b>Cross-modal adaptive monitoring:</b> the system watches its own behaviour and combines different kinds of "
  "information (photo, the farmer’s text, place, weather or sensor readings), changing how it uses them depending "
  "on the situation.")
p("The synopsis set four objectives: (1) study lightweight LLMs and compression for smart agriculture; "
  "(2) develop the framework; (3) test it on benchmark datasets and edge hardware; (4) compare it with existing "
  "models on accuracy, size, latency and memory.")
p("The work in this report covers the <b>lightweight half</b> plus one part of the monitoring idea: the small model "
  "monitors its own confidence and asks a big model for help when it is unsure. It became one complete conference "
  "paper (“paper 1”). The cross-modal fusion part (photo + text + place + weather) is designed but not yet run; "
  "it is planned as paper 2 (Part E).")

h("2. The base paper and the gap we went after")
p("Our base paper is <b>Farm-LightSeek</b> (IEEE Internet of Things Magazine, 2025). It builds an edge-centric "
  "farm IoT system and puts a small multimodal model on the edge nodes. The model is a LLaVA-style model (Guide C15) "
  "that was shrunk by distillation to about 1 billion parameters; its language part is <b>Qwen2.5-0.5B</b>. "
  "It was tested on the <b>Agri-LLaVA VQA-Bench</b>, a set of plant photos with questions and expert answers.")
t([
    ["System (numbers reported by Farm-LightSeek)", "Size", "Closed (yes/no) accuracy %", "Open (free text) F1"],
    ["TinyLLaVA", "2.7B", "77.5", "22.1"],
    ["Mini-Gemini", "2B", "81.1", "27.3"],
    ["Qwen-VL-Chat", "7B", "84.5", "30.2"],
    ["Farm-LightSeek (base paper)", "~1B", "85.9", "28.7"],
    ["Agri-LLaVA", "7B", "89.3", "30.8"],
], [0.46, 0.12, 0.22, 0.20])
p("Two things stand out. First, all systems are weak on <b>open</b> questions (F1 around 22–31 out of 100). "
  "Second, the small base-paper model is below the 7B Agri-LLaVA on open questions; the authors themselves name "
  "open-ended reasoning and rare categories as its weak points. The base paper also reports no memory or speed "
  "numbers and has no way for the model to say “I am not sure”.")
p("From this we set four research questions for paper 1:")
t([
    ["", "Question", "Why it matters"],
    ["Q1", "How good can a model under 1B parameters get on this benchmark with a modern backbone and plain fine-tuning?",
     "Sets an honest baseline before adding anything clever."],
    ["Q2", "Does distillation from a big teacher help such a student, and if so which kind and when?",
     "Distillation is the main tool of the base paper and of the thesis synopsis."],
    ["Q3", "Can the small model recognise its own likely mistakes and send only those questions to a big model?",
     "This is the “monitoring” idea: most questions stay on the cheap device."],
    ["Q4", "Does the specialised small model still work on real farmer questions it was not trained for?",
     "A model that only works on one benchmark is not useful in the field."],
], [0.06, 0.52, 0.42])

if not COMBINED:
    h("3. Ideas we used that are not in the old guide")
    h3("3.1 Supervised fine-tuning (SFT)")
    p("Training the model directly on the correct answers: for each training question the model sees the photo and "
      "question and is trained to produce the expert answer word by word (cross-entropy loss). This is the plain "
      "baseline that every other method has to beat.")
    h3("3.2 Class-balanced (CB) weighting")
    p("The benchmark has 102 pest and disease categories, but some appear many times and some only a few times. "
      "Class-balanced weighting (Cui et al., 2019) gives training examples from rare categories a larger weight. The "
      "weight of a category with n examples is (1 − β)/(1 − βⁿ) with β = 0.999, normalised so the average weight is 1. "
      "The aim was to help the model on rare diseases.")
    h3("3.3 Top-k teacher cache (offline distillation)")
    p("Distillation needs the teacher’s probability for every possible next word at every answer position. The teacher "
      "(16 GB) and the student being trained do not fit together on our 40 GB GPU slice. So we ran the teacher once over "
      "all training answers and saved only its 64 most likely next tokens and their log-probabilities at each position "
      "(the rest of the probability is spread evenly over the other tokens). This “cache” is 401 MB and on average "
      "holds 98.3% of the teacher’s probability mass, so almost nothing is lost. The student is then trained alone, "
      "reading the cache.")
    h3("3.4 Confidence, escalation and how we measure them")
    p("While the student writes its answer it already computes the probability of each word it writes, so a "
      "confidence score costs nothing extra. We tried four scores: the average (geometric mean) word probability, the "
      "lowest word probability, one minus the average uncertainty (entropy), and a <b>type-aware</b> score: for yes/no "
      "questions it uses how strongly the model prefers “yes” over “no” (or the reverse) at the first word; for open "
      "questions it uses the average word probability.")
    p("<b>Escalation</b> (also called a cascade): if the confidence is below a threshold, the question is sent to the "
      "big teacher model (“the cloud”) and the teacher’s answer is used. The threshold is chosen so that a target "
      "share of questions (for example 30%) is escalated. We measure:")
    b("<b>Error AUROC</b>: if we pick one wrong and one correct answer at random, how often does the wrong one have "
      "lower confidence? 0.5 = no better than guessing, 1.0 = perfect.",
      "<b>AURC</b> (area under the risk–coverage curve): keep only the most confident answers and look at the error "
      "rate as more and more answers are kept. Lower is better.",
      "<b>Cascade curve</b>: overall quality of the student + teacher system against the share of questions escalated, "
      "compared with escalating random questions and with always using the teacher.")
    h3("3.5 WiSE-FT (weight interpolation)")
    p("Fine-tuning a model on a narrow task can make it forget general knowledge. WiSE-FT (Wortsman et al., CVPR 2022) "
      "fixes this without any extra training: take the original weights and the fine-tuned weights and average them, "
      "new = (1 − α) × original + α × fine-tuned. α = 1 is the fine-tuned model, α = 0 the original, α = 0.5 halfway.")
    h3("3.6 LLM-as-judge")
    p("Word-overlap F1 punishes correct answers that use different words (“leaf blight” vs “blight of leaves”). An "
      "independent large language model can read the question, the expert answer and the model’s answer and judge "
      "whether they mean the same. We used <b>phi-4</b> (14.7B, Microsoft, MIT licence), a different model family from "
      "our student and teacher, so it has no reason to favour them.")
    h3("3.7 Seeds and the paired bootstrap test")
    p("Training has randomness (data order, initialisation of new parts). Running the same recipe with a different "
      "random <b>seed</b> gives a slightly different model. With only 429 test questions, differences of 1–2 points can "
      "be pure luck. So headline results were run with <b>3 seeds</b>, and two methods were compared with a "
      "<b>paired bootstrap</b>: resample the 429 test questions with replacement 10,000 times, recompute the difference "
      "each time, and see how often it flips sign. This gives a p-value; p &lt; 0.05 is taken as a real difference.")
    h3("3.8 MIG slices")
    p("An NVIDIA H100 GPU can be split into isolated parts called MIG (Multi-Instance GPU) slices. On the college HPC "
      "we get one slice, usually the “3g.40gb” type with about 40 GB of memory. Every design choice had to fit this.")
else:
    h("3. The concepts behind the work")
    p("All concepts used in the work (fine-tuning, LoRA, distillation and its variants, class-balanced weighting, "
      "quantization, confidence and escalation, the metrics, WiSE-FT, the LLM judge, seeds and the bootstrap test, "
      "and the HPC set-up) are explained in Part I.")

# ---------------------------------------------------------------------------------------------
part("Part B — Setup: hardware, data, models and rules")
h("4. Where everything ran")
p("<b>All training and testing ran on the NIT Jalandhar HPC cluster</b>, on one MIG slice of an NVIDIA H100 GPU. "
  "The Mac was used only for writing code, copying files, version control (Git/GitHub) and writing the paper and "
  "reports. This was a deliberate rule: no experiment results come from the laptop.")
h3("4.1 HPC rules we followed")
b("Log in with an SSH key, only from the campus network. Bookings last 15 days and must be renewed in the ERP "
  "(Equipment Booking). Our account expired on 30 October 2026, after all experiments had finished.",
  "Nothing heavy on the login node: only copying files, submitting and checking jobs.",
  "All work through the <b>PBS</b> batch system: GPU jobs to the queue <i>workq</i>, CPU-only jobs to <i>cpuq</i>.",
  "One GPU instance per user at a time, so GPU jobs had to run one after another (chained with "
  "<i>-W depend=afterany</i>).",
  "Per-job limits: 48 hours, 8 CPU cores, 32 GB RAM, 1 GPU. A 72-hour request was rejected.",
  "The workq monitor kills any process that uses the CPU without holding a GPU. So every GPU script first claims "
  "the GPU (<i>agrivlm.vlm.claim_gpu()</i>) before loading data or models.",
  "The HPC facility must be acknowledged in publications; the exact text is in the camera-ready paper.")
h3("4.2 Job tools we wrote")
b("<b>run_gpu.pbs</b>: a GPU job wrapper. It finds a free MIG slice with <i>pick_mig.py</i> (which reads "
  "nvidia-smi and never takes a whole unpartitioned GPU), waits for one if all are busy (we sometimes waited up "
  "to 2.6 hours), pins it with CUDA_VISIBLE_DEVICES, then runs the experiment script.",
  "<b>cpu_job.pbs</b>: the same for CPU work (downloads, scoring, analysis).",
  "<b>Smoke jobs</b>: every pipeline stage was first run on about 20 examples in under 15 minutes, to catch bugs "
  "before spending GPU hours. This replaced the manual’s advice to test locally, since we did not run models on the Mac.",
  "<b>Long jobs with resume</b>: queue waits were long, so we preferred one 47-hour job containing a whole plan, "
  "plus a second “resume” job that starts after it. Every script skips outputs that already exist, so a "
  "stopped job can simply be resubmitted.")
h3("4.3 Software")
p("The Python environment (PyTorch 2.6 with CUDA 12.4, Hugging Face transformers) was built on the HPC by a CPU job. "
  "Our code is a small package, <i>agrivlm</i>, described in Section 9.")

h("5. Data")
h3("5.1 Agri-LLaVA VQA-Bench (main benchmark)")
p("Released by the Agri-LLaVA authors under the CC-BY-NC-4.0 licence (non-commercial research only; we never "
  "commit images or model weights to GitHub).")
t([
    ["Part", "Contents"],
    ["Training split", "1,839 question–answer turns on 385 photos, 102 pest and disease categories"],
    ["Test split", "429 questions on 97 photos, 86 categories: 206 closed (yes/no) + 223 open (free text). "
                   "No photo appears in both training and test."],
    ["Instruction-tuning set", "6,160 multi-turn conversations, 29,273 question–answer turns, 5,813 photos"],
    ["Feature-alignment set (~59 GB)", "Not downloaded: our student is already image-aligned, and the HPC disk was nearly full"],
], [0.32, 0.68])
p("Closed questions are scored by accuracy; open questions by token-level F1 (word overlap with the expert answer, "
  "0–100), using the benchmark’s own scoring code unchanged. A stricter version that requires the first yes/no word "
  "to match gave identical numbers for every model. For escalation we also use a single “VQA score”: the average "
  "per-question score (1/0 for closed, F1 for open).")
h3("5.2 The held-out setting (for unseen diseases)")
p("In the public release every test category also appears in training, so it cannot tell us how the model handles a "
  "disease it never saw. We built a <b>held-out setting</b>: 20 of the 102 categories (20%, chosen with a fixed random "
  "seed) were removed from all VQA training data. 67 test questions are about these held-out categories. "
  "(The instruction set has no category labels, so it may still mention these diseases; “held-out” means unseen in "
  "task-specific training.)")
h3("5.3 Validation split")
p("The benchmark has no validation split. For the later experiments where we had to choose between settings, we "
  "carved one out: 15% of the <b>training</b> photos (fixed seed). Settings were chosen there, never on the test set.")
h3("5.4 AgMMU (second benchmark)")
p("AgMMU (2025) is built from real questions that growers sent to US agricultural extension experts. We used its "
  "771 four-option multiple-choice questions (1–3 photos each, five topics: disease, insect, management, species, "
  "symptom). No model was trained on it; it tests whether the models still work on a different kind of question. "
  "We also checked CDDM (a large crop-disease VQA corpus) but could not obtain it under a clear licence.")

h("6. Models")
t([
    ["Role", "Model", "Size", "Why this one"],
    ["Teacher", "Qwen2.5-VL-7B-Instruct + LoRA", "8.3B (≈16 GB)",
     "Strong open vision-language model; uses the same Qwen tokenizer as the student, so their word "
     "probabilities can be compared directly."],
    ["Student", "InternVL3-1B (hf version)", "0.94B",
     "Its language part is Qwen2.5-0.5B, the same one the base paper uses, so the comparison is fair. "
     "Already image-aligned, so no 59 GB alignment stage. Supported natively by transformers."],
    ["Reference", "Qwen2.5-VL-3B", "3.8B", "Zero-shot reference only"],
], [0.12, 0.28, 0.14, 0.46])
p("The student has three parts: a 300M-parameter vision encoder (InternViT), a small projector, and the "
  "Qwen2.5-0.5B language model. Photos are cut into up to four 448×448 tiles plus one small thumbnail of the "
  "whole image.")
p("We first planned InternVL2.5-1B as the student but switched to InternVL3-1B because 2.5 needs custom remote code "
  "that may not load with current transformers, while 3 is supported directly and has the same language model. "
  "Before any distillation we checked that teacher and student tokenizers give the same id for every token from 0 to "
  "151,664 (the student only adds ten special image tokens), so their distributions line up token by token.")

h("7. Evaluation rules (fixed before the experiments)")
b("Every model gets the question followed by “Answer the question using a single word or phrase.” and answers "
  "with greedy decoding (always the most likely word). Same prompt and scorer for all our models.",
  "Students: 3 training seeds for headline rows; we report mean ± standard deviation and paired-bootstrap p-values "
  "(10,000 resamples) on seed-averaged per-question scores.",
  "Prior-work rows are copied from the Farm-LightSeek paper (Table III); they used their own prompts. Our zero-shot "
  "rows show that the prompt alone does not explain our gains.",
  "Our main distillation method — reverse KL + class-balanced weights — was <b>fixed in advance</b>, before any "
  "result. Other variants were treated as ablations. When on-policy distillation was added later, its exact "
  "configuration was fixed before its own results were seen. Both facts are stated openly in the paper.",
  "No hyper-parameter was tuned on the test set. Negative results are reported, not hidden.")

add_finetuning(h, h3, p, b, t, box)

h("9. The code (agrivlm)")
t([
    ["Part", "What it does"],
    ["src/agrivlm/vlm.py", "Loading models and processors, prompts, generation with token probabilities, yes/no scoring, int8, claim_gpu()"],
    ["src/agrivlm/train_core.py", "Training loop: SFT, offline and on-policy KD, CB weights, label masking"],
    ["src/agrivlm/data/", "Readers for Agri-LLaVA and AgMMU, held-out and validation splits"],
    ["src/agrivlm/distill/", "The four divergences (FKL, RKL, SKL, SRKL) on top-k caches"],
    ["src/agrivlm/routing/, eval/", "Confidence scores, escalation, AURC/AUROC, the official scorer"],
    ["scripts/", "train.py, infer_vqa.py, cache_teacher.py, gen_student.py, eval_agmmu.py, escalation.py, bench_latency.py, paper_numbers.py"],
    ["scripts/exp/*.sh, scripts/hpc/", "One driver script per experiment; PBS wrappers"],
    ["future/01–07/", "Follow-up experiments, each with a README and run.sh"],
    ["outputs/", "Every prediction file and report (the evidence behind each number)"],
    ["paper/", "LaTeX source; generated/ holds tables and figures made by paper_numbers.py"],
], [0.3, 0.7])
p("<b>Every number in the paper is regenerated from the saved prediction files</b> by one script "
  "(<i>scripts/paper_numbers.py</i>), so no number is typed in by hand.")

# ---------------------------------------------------------------------------------------------
part("Part C — The experiments, one by one")
p("The main experiments (E0–E7) ran from 16 to 22 October 2026. Follow-up experiments (F01–F07, folder "
  "<i>agrivlm/future/</i>) ran from 23 to 28 October, and F08 on 2–3 December. For each one: what we wanted to learn, what we did, what came "
  "out, and what it means.")

h("E0. Checking the machine and the tokenizers")
p("<b>Aim:</b> make sure the GPU slice, software and models behave as assumed before spending GPU hours. "
  "<b>Done:</b> a GPU job reported the slice (H100 MIG 3g.40gb, 39.5 GiB usable); a CPU job built the environment; "
  "a script compared the two tokenizers. <b>Result:</b> everything as planned; vocabularies identical for ids "
  "0–151,664. <b>Meaning:</b> token-level distillation between these two models is valid, and every planned job "
  "fits in one slice if teacher and student are not loaded together.")

h("E1. Zero-shot baselines")
p("<b>Aim:</b> how good are the models before any farm training? <b>Done:</b> InternVL3-1B, Qwen2.5-VL-3B and "
  "Qwen2.5-VL-7B answered the 429 test questions with our prompt and scorer.")
t([
    ["Model (no training)", "Size", "Closed %", "Open F1"],
    ["InternVL3-1B (our student’s starting point)", "0.9B", "75.2", "10.5"],
    ["Qwen2.5-VL-3B", "3.8B", "78.6", "10.9"],
    ["Qwen2.5-VL-7B (our teacher’s starting point)", "8.3B", "73.8", "11.2"],
], [0.55, 0.13, 0.16, 0.16])
p("<b>Meaning:</b> even the 7B model scores only about 11 open F1. General models know botany but not the "
  "benchmark’s vocabulary of pest and disease names and its short-answer style. Training on farm data is essential; "
  "model size alone does not solve it.")

h("E2. Training the teacher")
p("<b>Aim:</b> a strong teacher, both for distillation and as the “cloud” model. <b>Done:</b> Qwen2.5-VL-7B "
  "with LoRA (recipe in Section 8), 6.1 hours. <b>Result: 92.2% closed, 47.9 open F1</b> — higher than every "
  "system in the base paper’s comparison table, on both question types. <b>Meaning:</b> the teacher is clearly "
  "stronger than any small model, so there is something to distil and something worth escalating to.")

h("E3. The teacher cache")
p("<b>Aim:</b> store the teacher’s knowledge so the student can be trained alone. <b>Done:</b> the teacher read every "
  "training answer (teacher forcing) and its top-64 tokens per position were saved. <b>Result:</b> 401 MB, 98.3% of "
  "probability mass kept. A side finding: the teacher’s single most likely token matches the ground-truth token only "
  "66% of the time, so its soft targets carry noise as well as knowledge — this later helps explain E4.")

h("E4. The student: plain fine-tuning vs offline distillation")
p("<b>Aim:</b> answer Q1 and the first half of Q2. <b>Done:</b> trained the student with SFT, and with SFT plus "
  "each of four divergences on the teacher cache (forward KL, reverse KL, skew KL and skew reverse KL with α = 0.1; "
  "see Guide C7), each with and without class-balanced weights — 10 configurations. SFT, RKL and the pre-registered "
  "RKL + CB got 3 seeds; the others one seed. We also ran SFT with twice as many training steps, as a compute control.")
t([
    ["Student variant (0.9B)", "Seeds", "Closed %", "Open F1", "p vs SFT (closed / open)"],
    ["SFT (plain fine-tuning)", "3", "87.7 ± 1.5", "41.8 ± 1.0", ""],
    ["SFT + CB", "1", "85.9", "41.2", ""],
    ["SFT, 2× steps (compute control)", "1", "87.4", "43.2", ""],
    ["Offline FKL", "1", "86.4", "43.6", ""],
    ["Offline FKL + CB", "1", "87.9", "40.0", ""],
    ["Offline RKL", "3", "87.2 ± 1.5", "40.5 ± 1.6", "0.64 / 0.28"],
    ["Offline RKL + CB (fixed in advance)", "3", "85.3 ± 2.0", "39.4 ± 0.8", "0.005 / 0.10"],
    ["Offline SKL", "1", "88.3", "42.7", ""],
    ["Offline SKL + CB", "1", "86.9", "41.9", ""],
    ["Offline SRKL", "1", "86.9", "43.2", ""],
    ["Offline SRKL + CB", "1", "87.9", "41.5", ""],
], [0.40, 0.09, 0.16, 0.15, 0.20])
p("<b>Result 1 (Q1): plain fine-tuning is already very strong.</b> The 0.9B student reaches 87.7% closed and "
  "<b>41.8 open F1</b>: 13.1 F1 above Farm-LightSeek (28.7) — about 46% better — and 11.0 above the 7B Agri-LLaVA "
  "(30.8), with the same language model as the base paper. On closed questions it is in the same range as published "
  "systems (Agri-LLaVA 89.3, Farm-LightSeek 85.9). We think the gain comes mainly from the stronger, already "
  "image-aligned InternVL3 backbone with high-resolution tiling, and from training on both the instruction data and "
  "the VQA training split; we did not separate these factors.")
p("<b>Result 2 (Q2, first half): offline distillation does not help when all the training data is available.</b> "
  "No variant is significantly better than SFT. Our pre-registered choice (RKL + CB) is significantly <i>worse</i> on "
  "closed questions (85.3 vs 87.7, p = 0.005), and CB weighting lowered closed accuracy in three of five pairs. "
  "The single-seed rows that look higher (e.g. FKL 43.6 F1) are within two standard deviations of SFT and are not "
  "treated as improvements. Likely reason: with about 31,000 labelled turns the correct answers already contain most of "
  "what the teacher knows, and the teacher’s soft targets (66% top-1 agreement) add noise.")

h("E4c. On-policy distillation")
p("<b>Why it was added:</b> after the seed-0 results of E4 showed offline distillation ≈ SFT, we looked for the "
  "known weakness of offline distillation: the student only ever sees correct answers during training, but at test "
  "time it continues from its own words (Guide C8; GKD, Agarwal et al., ICLR 2024). The configuration was fixed before "
  "its results, and the paper says that this step was decided after seeing E4 seed-0 results.")
p("<b>Done:</b> (1) the SFT student wrote one answer to every training prompt (sampling, temperature 1); (2) the "
  "teacher scored these answers and a second top-64 cache was saved; (3) a fresh student was trained on the correct "
  "answers (cross-entropy + reverse KL) plus its own answers (reverse KL only), with CB weights. Ablations: without CB, "
  "and the 2× steps SFT control.")
t([
    ["Variant", "Seeds", "Closed %", "Open F1", "p vs SFT"],
    ["SFT", "3", "87.7 ± 1.5", "41.8 ± 1.0", ""],
    ["On-policy RKL", "1", "86.4", "41.0", ""],
    ["On-policy RKL + CB", "3", "88.2 ± 0.7", "42.2 ± 1.0", "0.69 / 0.73"],
    ["SFT, 2× steps", "1", "87.4", "43.2", ""],
], [0.40, 0.10, 0.17, 0.17, 0.16])
p("<b>Result:</b> on-policy distillation gives the highest means among the three-seed rows, but the difference to SFT "
  "is small and not significant, and the equal-compute SFT run is as good. <b>Meaning:</b> with full data, on-policy "
  "distillation is not a free win either. We still used the on-policy student as our main student afterwards, because "
  "it was the best on average and (below) better calibrated.")
p("A detail that does matter: per category, the gain of on-policy KD over SFT is larger for <b>rarer</b> categories "
  "(Spearman ρ = −0.28, permutation p = 0.01). Distillation helps most where labelled data is scarce.")
f("fig_gain_vs_freq.png", "Figure 1. Per-category gain of on-policy KD over SFT against the number of training turns of "
  "the category (seed-averaged). Rare categories gain more.", 10.5)

h("E4b. Held-out categories: distillation with less supervision")
p("<b>Aim:</b> test the idea from Figure 1 directly — does distillation help when part of the supervision is missing? "
  "<b>Done:</b> the whole pipeline was repeated in the held-out setting (Section 5.2): a new teacher, new caches and "
  "new students (SFT and on-policy RKL + CB, 3 seeds each), all trained without the 20 held-out categories.")
t([
    ["Model (held-out setting)", "Seeds", "Seen: closed", "Seen: open F1", "Held-out: closed", "Held-out: open F1"],
    ["Teacher (LoRA, held-out)", "1", "92.1", "44.4", "89.3", "30.8"],
    ["Student SFT", "3", "83.3 ± 0.3", "40.7 ± 0.9", "84.5 ± 2.1", "32.9 ± 0.7"],
    ["Student on-policy RKL + CB", "3", "89.1 ± 0.6", "44.3 ± 2.2", "78.6 ± 0.0", "28.8 ± 0.8"],
    ["p (on-policy vs SFT)", "", "&lt; 0.001", "0.013", "0.077", "0.22"],
], [0.28, 0.10, 0.15, 0.15, 0.16, 0.16])
p("<b>Result:</b> on the categories that remain, on-policy distillation now helps clearly and significantly: closed "
  "83.3 → 89.1% (p &lt; 0.001), open 40.7 → 44.3 F1 (p = 0.013), consistent over three seeds. On the held-out "
  "categories it does not help (open F1 32.9 → 28.8, not significant): the student copies a teacher that has not seen "
  "those diseases either. <b>Meaning:</b> distillation is useful when supervision is limited and the teacher still "
  "knows more than the labels show.")

h("E5. Confidence and escalation (Q3)")
p("<b>Aim:</b> can the student tell when it is probably wrong, and can that be used to send only hard questions to the "
  "teacher? <b>Done:</b> computed the four confidence scores (Section 3.4) for the SFT and on-policy students (3 seeds), "
  "measured AURC and AUROC, and built a calibrated cascade: the threshold for a target escalation rate is fitted on "
  "half of the test photos and evaluated on the other half, repeated over 20 random splits × 3 seeds.")
t([
    ["Student", "Confidence score", "AURC (lower better)", "Error AUROC", "Held-out-category AUROC"],
    ["SFT", "mean token probability", "0.141", "0.860", "0.498"],
    ["SFT", "min token probability", "0.138", "0.871", "0.500"],
    ["SFT", "1 − normalised entropy", "0.140", "0.865", "0.504"],
    ["SFT", "type-aware (ours)", "0.138", "0.862", "0.504"],
    ["On-policy RKL + CB", "mean token probability", "0.131", "0.876", "0.527"],
    ["On-policy RKL + CB", "min token probability", "0.129", "0.880", "0.530"],
    ["On-policy RKL + CB", "1 − normalised entropy", "0.128", "0.886", "0.525"],
    ["On-policy RKL + CB", "type-aware (ours)", "0.131", "0.878", "0.533"],
], [0.22, 0.27, 0.17, 0.14, 0.20])
t([
    ["Student", "Target rate", "Realised rate", "Cascade (VQA score)", "Random escalation", "Teacher only"],
    ["SFT", "10%", "10.5%", "65.6 ± 2.0", "64.6", "69.5"],
    ["SFT", "20%", "20.3%", "67.1 ± 1.9", "65.1", "69.5"],
    ["SFT", "30%", "30.3%", "68.5 ± 1.7", "65.7", "69.5"],
    ["On-policy RKL + CB", "10%", "10.3%", "66.0 ± 2.0", "64.9", "69.5"],
    ["On-policy RKL + CB", "20%", "19.5%", "67.5 ± 2.0", "65.4", "69.5"],
    ["On-policy RKL + CB", "30%", "29.6%", "68.4 ± 2.0", "65.9", "69.5"],
], [0.24, 0.12, 0.13, 0.19, 0.17, 0.15])
p("<b>Result:</b> all four scores spot the student’s wrong answers well (error AUROC 0.86–0.89). The calibrated "
  "thresholds hit the target rates closely (29.6% realised for a 30% target). Escalating the least confident 30% "
  "raises the VQA score from 64.3 (student alone) to <b>68.4</b>, against 65.9 for escalating a random 30% and 69.2 "
  "for always using the teacher on the full test set (69.5 in the split-averaged table above); the difference to the "
  "teacher is not significant (p = 0.44). The cascade recovers about "
  "<b>84%</b> of the student–teacher gap, random escalation about 30%.")
f("fig_cascade.png", "Figure 2. Quality of the student + teacher system against the share of questions escalated "
  "(questions ranked by the student’s type-aware confidence; mean over three seeds).", 11)
f("fig_risk_coverage.png", "Figure 3. Risk–coverage curves: error rate among the answers the student keeps, as more "
  "answers are kept.", 10)
p("<b>Important negative result:</b> the same scores do <b>not</b> recognise questions about held-out diseases "
  "(AUROC 0.50–0.53, i.e. chance). The student is as confident about diseases it never trained on as about familiar "
  "ones. So confidence-based escalation saves cost on normal questions but is not a safety net for new diseases — "
  "that needs a dedicated detector (paper 3).")

h("E6. Deployment cost (Objective 4)")
p("<b>Aim:</b> measure what the base paper did not: memory and speed. <b>Done:</b> batch size 1, 100 test questions "
  "on the GPU slice and 40 on 4 CPU cores (a stand-in for a small edge computer).")
t([
    ["Model", "Hardware / precision", "Peak memory", "Median time (p50)", "p95", "Tokens/s"],
    ["Student 0.9B", "H100 slice, BF16", "1.92 GiB", "0.074 s", "0.428 s", "23.2"],
    ["Student 0.9B", "H100 slice, NF4 4-bit", "1.03 GiB", "0.104 s", "0.204 s", "21.6"],
    ["Student 0.9B", "4 CPU cores, FP32", "5.89 GiB", "13.0 s", "26.8 s", "0.2"],
    ["Teacher 8.3B", "H100 slice, BF16", "15.60 GiB", "0.134 s", "0.252 s", "18.3"],
], [0.17, 0.25, 0.15, 0.17, 0.12, 0.14])
p("<b>Result:</b> the student needs <b>8–15× less GPU memory</b> than the teacher (1.0–1.9 GB vs 15.6 GB), which puts "
  "it within reach of 4–8 GB embedded GPUs such as Jetson boards. On the big GPU it is not much faster than the "
  "teacher, because answers are only a few words long and both models spend most time on fixed overhead. On CPU it is "
  "slow (13 s per question). This led to F03.")

h("E7. Very little data (10% of photos)")
p("<b>Aim:</b> push E4b further — does distillation help when only 10% of the VQA training photos are used? "
  "<b>Done:</b> teacher retrained on the 10% subset; SFT and on-policy students, 3 seeds each. The planned 25% and 50% "
  "runs were cancelled because the 10% result already answered the question.")
t([
    ["VQA data used", "Teacher closed / open", "Student SFT closed / open", "Student on-policy KD closed / open"],
    ["10%", "89.3 / 30.0", "84.6 ± 0.6 / 25.1 ± 2.0", "84.3 ± 2.3 / 24.8 ± 1.3"],
    ["100%", "92.2 / 47.9", "87.7 ± 1.5 / 41.8 ± 1.0", "88.2 ± 0.7 / 42.2 ± 1.0"],
], [0.16, 0.22, 0.31, 0.31])
p("<b>Result:</b> no gain from distillation, because the teacher itself became weak (30.0 F1). <b>Meaning (together "
  "with E4 and E4b):</b> distillation helps only when labels are limited <i>and</i> the teacher is still clearly "
  "stronger than what the student can learn from the labels. It should not be added by default.")

h("F01. A stronger student? (chosen on the validation split)")
p("<b>Aim:</b> could simple changes make the student better? <b>Done:</b> four variants — 4 or 8 image tiles, vision "
  "encoder frozen or trained (learning rate 2×10⁻⁶) — compared on the validation split (Section 5.3), then the winner "
  "tested on the test set with 3 seeds. <b>Result:</b> training the vision encoder won on validation (+5.3 open F1), "
  "but on the test set the gain disappeared: 87.1% / 42.6 vs 87.7% / 41.8 (p = 0.29 / 0.42). <b>Meaning:</b> "
  "single-seed differences on a few hundred questions are unreliable; the default recipe stays.")

h("F02. A learned router instead of a simple score?")
p("<b>Aim:</b> maybe a small trained model decides better which questions to escalate. <b>Done:</b> a logistic "
  "regression over the student’s features (token probabilities and entropies, yes/no margin, answer length, question "
  "form), trained with image-grouped cross-fitting so it never sees the photo it is judging. <b>Result:</b> 68.0 vs "
  "68.4 for the simple type-aware score at 30% escalation (p = 0.46). <b>Meaning:</b> the free confidence score is "
  "already enough.")

h("F03. Faster CPU inference")
p("<b>Aim:</b> make CPU-only use practical. <b>Done:</b> the on-policy student on 4 CPU cores, 40 questions, with "
  "fewer image tiles and with dynamic int8 weights.")
t([
    ["Setting (4 CPU cores)", "Median time / question", "Closed %", "Open F1"],
    ["FP32, 4 tiles", "11.8 s", "88.8", "43.6"],
    ["FP32, 1 tile", "5.3 s", "88.3", "42.3"],
    ["int8 weights, 1 tile", "1.8 s", "83.0", "33.8"],
], [0.4, 0.24, 0.18, 0.18])
p("<b>Result:</b> one tile halves the time (5.3 s) and costs only 0.5 closed / 1.3 F1 points against four tiles on the "
  "same CPU. int8 is three times faster again but loses 5–10 points, so we do not recommend it. (The E6 CPU figure of "
  "13.0 s and this 11.8 s are two separate measurements of the 4-tile setting.) <b>Meaning:</b> CPU-only inference "
  "works but is still seconds per question; a real low-cost device test is still to do.")

h("F04. Transfer to AgMMU (Q4) — and the forgetting problem")
p("<b>Aim:</b> does the specialised model still work on real farmer questions? <b>Done:</b> all models answered AgMMU’s "
  "771 multiple-choice questions without further training. The prediction is the most probable option letter from one "
  "forward pass, and that probability is the confidence.")
t([
    ["Model", "All", "Disease", "Insect", "Manage.", "Species", "Symptom"],
    ["InternVL3-1B, zero-shot", "63.8", "47.9", "67.4", "71.8", "55.2", "73.2"],
    ["Student SFT (fine-tuned on Agri-LLaVA)", "48.8", "27.9", "46.5", "56.4", "37.9", "68.7"],
    ["Student on-policy KD + CB", "46.3", "31.4", "54.2", "54.6", "31.0", "56.4"],
    ["Student SFT, trained vision encoder", "50.1", "28.6", "50.0", "57.1", "41.4", "67.6"],
    ["Qwen2.5-VL-7B, zero-shot", "79.6", "69.3", "77.1", "84.0", "82.1", "83.8"],
    ["Teacher (7B + LoRA)", "79.8", "70.7", "72.2", "85.3", "80.7", "87.2"],
], [0.37, 0.09, 0.1, 0.1, 0.11, 0.11, 0.12])
p("<b>Result:</b> a clear cost of specialisation for the small model. Before training it scores 63.8%; after full "
  "fine-tuning on Agri-LLaVA data our students drop to <b>46–51%</b> (p &lt; 0.001), worst on disease identification. "
  "The LoRA teacher does <b>not</b> forget (79.8% vs 79.6% zero-shot). Escalation still helps here: sending the 30% "
  "least confident questions to the teacher gives 59.7% vs 56.3% for random escalation (68.9% vs 63.0% at 50%), but "
  "confidence is a weaker error detector on this unfamiliar data (AUROC 0.68 vs 0.88). <b>Meaning:</b> fully "
  "fine-tuning a small model overwrites general knowledge, while light-touch adaptation of a big model keeps it. "
  "This needed a fix (F05).")

h("F05 / F06. Fixing the forgetting: WiSE-FT, a LoRA student, and the final system")
p("<b>Aim:</b> keep the farm-specific skill and get back the general knowledge. <b>Done:</b> (1) WiSE-FT "
  "(Section 3.5) between the zero-shot InternVL3-1B and our fine-tuned students at α = 0.25, 0.5, 0.75 and 1, first "
  "one seed (F05), then three seeds (F06); (2) for comparison, a student adapted with LoRA (rank 64) instead of full "
  "fine-tuning, 3 seeds; (3) the final deployed system evaluated end to end. For F06 the fully fine-tuned students "
  "of seeds 1 and 2 were trained again (their earlier checkpoints were not kept, to save HPC disk space), so the SFT "
  "numbers in this part (86.9 / 42.8) differ slightly from E4 (87.7 / 41.8) — normal seed-to-seed variation.")
t([
    ["Student", "α", "VQA closed", "VQA open F1", "AgMMU acc."],
    ["(zero-shot)", "0", "75.2", "10.5", "63.8"],
    ["SFT", "0.25", "84.0 ± 1.7", "23.5 ± 0.3", "64.9 ± 0.4"],
    ["SFT", "0.5", "85.8 ± 2.0", "35.3 ± 0.7", "62.7 ± 0.9"],
    ["SFT", "0.75", "86.4 ± 2.1", "40.8 ± 1.3", "58.3 ± 2.5"],
    ["SFT", "1 (no mixing)", "86.9 ± 1.8", "42.8 ± 1.4", "51.3 ± 3.2"],
    ["On-policy KD", "0.25", "86.1 ± 1.2", "26.0 ± 0.5", "64.9 ± 0.4"],
    ["On-policy KD", "0.5", "88.3 ± 0.5", "37.4 ± 1.7", "62.3 ± 0.4"],
    ["On-policy KD", "0.75", "88.7 ± 0.7", "40.4 ± 2.5", "56.6 ± 2.7"],
    ["On-policy KD", "1 (no mixing)", "88.0 ± 1.0", "42.1 ± 2.0", "46.0 ± 3.0"],
], [0.26, 0.17, 0.19, 0.19, 0.19])
f("fig_wise.png", "Figure 4. In-domain (VQA-Bench open F1) against out-of-domain (AgMMU accuracy) along the WiSE-FT "
  "path (seed 0). Moving α trades one for the other.", 11)
p("<b>Result:</b> mixing the weights removes most of the forgetting at no training cost. For the on-policy student, "
  "α = 0.5 gives <b>88.3% closed, 37.4 open F1 and 62.3% on AgMMU</b> — AgMMU within 1.5 points of the original "
  "model, and open F1 still well above every published system (28.7–30.8). α = 0.75 keeps more in-domain skill "
  "(40.4 F1) with partial recovery (56.6%). α was not tuned; the whole curve is reported.")
t([
    ["Student adaptation (3 seeds)", "VQA closed", "VQA open F1", "AgMMU acc."],
    ["Zero-shot InternVL3-1B", "75.2", "10.5", "63.8"],
    ["LoRA (r = 64)", "86.9 ± 0.5", "38.1 ± 1.3", "59.9 ± 0.8"],
    ["Full fine-tuning (SFT)", "86.9 ± 1.8", "42.8 ± 1.4", "51.3 ± 3.2"],
    ["Full fine-tuning + WiSE-FT (α = 0.5)", "85.8 ± 2.0", "35.3 ± 0.7", "62.7 ± 0.9"],
], [0.43, 0.19, 0.19, 0.19])
p("<b>LoRA for the student</b> forgets less than full fine-tuning (59.9% vs 51.3%) but also learns less (38.1 vs 42.8 "
  "F1). The on-policy student with WiSE-FT (88.3 / 37.4 / 62.3) is at least as good as LoRA on everything except "
  "open F1 (−0.7), so it became the <b>deployed edge model</b>.")
t([
    ["Benchmark", "Edge only (WiSE-FT student)", "Edge + 30% escalation", "Cloud teacher only"],
    ["VQA-Bench (VQA score)", "61.9", "67.2 (p = 0.04 vs teacher)", "69.2"],
    ["AgMMU (accuracy)", "62.3", "72.7 (p &lt; 0.001 vs teacher)", "79.8"],
], [0.25, 0.25, 0.28, 0.22])
p("<b>The final system:</b> escalating 30% of questions closes <b>73%</b> of the edge–cloud gap on VQA-Bench and "
  "<b>59%</b> on AgMMU. Unlike the fully fine-tuned student in E5, this more robust edge model no longer fully matches "
  "the teacher at 30% (p = 0.04). That is the price of keeping general knowledge; a deployment can move along this "
  "trade-off by choosing α and the escalation rate.")

h("F07. An independent judge for free-text answers")
p("<b>Aim:</b> make sure our conclusions are not an artefact of word-overlap F1. <b>Done:</b> phi-4 judged every open "
  "answer (score = its probability of saying “Yes, same key information”). We first checked the judge itself: it "
  "accepts the expert answer 98.2% of the time, accepts expert answers shuffled to the wrong question only 2.7% of the "
  "time, accepts 97.2% of exact matches, and its scores correlate with F1 (Spearman 0.72).")
t([
    ["Model (223 open questions)", "Seeds", "Token F1", "LLM-judge accuracy %"],
    ["InternVL3-1B, zero-shot", "1", "10.5", "22.4"],
    ["Qwen2.5-VL-7B, zero-shot", "1", "11.2", "29.6"],
    ["Teacher (7B + LoRA)", "1", "47.9", "51.6"],
    ["Student SFT", "3", "41.8 ± 1.0", "42.5 ± 1.6"],
    ["Student offline KD: RKL", "3", "40.5 ± 1.6", "42.2 ± 1.2"],
    ["Student offline KD: RKL + CB", "3", "39.4 ± 0.8", "41.0 ± 1.1"],
    ["Student on-policy KD + CB", "3", "42.2 ± 1.0", "45.6 ± 1.3"],
    ["Student LoRA", "3", "38.1 ± 1.3", "39.9 ± 1.2"],
    ["Student on-policy KD + CB, WiSE-FT α = 0.5", "3", "37.4 ± 1.7", "40.4 ± 1.6"],
], [0.50, 0.10, 0.18, 0.22])
p("<b>Result:</b> every conclusion holds. Offline distillation does not beat SFT; the teacher stays ahead of the best "
  "student (p = 0.02); on-policy KD has the best student score (45.6 vs 42.5), a larger margin than under F1 but still "
  "not significant (p = 0.09). Zero-shot models look better under the judge (22–30% vs 10–11 F1) because their long "
  "answers often contain the right fact, but they stay far below every fine-tuned model.")

add_f08(h, h3, p, b, t, box)

# ---------------------------------------------------------------------------------------------
part("Part D — Problems we hit and how we fixed them")
p("These are recorded because anyone re-running the code will meet the same issues.")
t([
    ["Problem", "What we saw", "Fix"],
    ["Qwen image size not limited", "The teacher ran out of GPU memory on large photos. The processor ignores the "
     "pixel limit passed when loading (the model’s own config wins).",
     "Set the image processor’s size limits directly after loading (load_processor); a check script confirms the "
     "number of image tokens."],
    ["InternVL pads on the left", "Even when right padding is requested, so the positions of the answer tokens were wrong "
     "and the loss was computed on the wrong words.", "Answer positions computed from the last real token."],
    ["Download job killed itself", "unrar piped into head, with pipefail on, made the whole job fail.",
     "Wrapped the command so a closed pipe is not an error."],
    ["AgMMU archive layout", "Images stored under a different folder name; a few PNG files truncated.",
     "Loader accepts both paths and skips unreadable images."],
    ["Shell precedence bug", "a || b && c in driver scripts ran steps in the wrong cases.", "Grouped with braces."],
    ["Resume skipped a broken file", "The “already done?” check accepted a half-written file.",
     "Write to *.tmp, then rename when complete."],
    ["Workq monitor kills jobs", "Processes that use CPU before touching the GPU were killed.",
     "claim_gpu() at the start of every GPU script."],
    ["Busy GPU slices", "All slices often in use by other users.",
     "Wrapper waits for a free slice (up to the job limit) instead of failing."],
    ["Full shared disk", "/Data1 often 95–100% full because of other users.",
     "Skipped the 59 GB alignment data; kept only needed checkpoints; deleted archives after extraction."],
], [0.22, 0.42, 0.36])

# ---------------------------------------------------------------------------------------------
part("Part E — The paper, the thesis status and what comes next")
h("10. Paper 1")
p("<b>Title:</b> “Know When to Ask: A Sub-1B Vision–Language Model with Confidence-Routed Cloud Escalation for "
  "Agricultural Pest and Disease Question Answering”.")
b("8 pages in IEEE conference format including references; 11 tables, 4 figures, 29 references.",
  "Two builds in <i>agrivlm/paper/final/</i>: an anonymous version for double-blind review and a named "
  "(camera-ready) version with the HPC acknowledgement.",
  "Structure: introduction with the four questions → related work → method → setup → results for Q1–Q4, deployment "
  "cost, AgMMU, WiSE-FT, LoRA, final system, LLM judge, extra analyses → discussion and limitations → conclusion.",
  "Every number and table is generated from saved predictions by one script.")
p("<b>Contributions claimed:</b> (1) a strong sub-1B baseline that beats published 1B and 7B systems on open "
  "questions; (2) a controlled, partly negative distillation study that shows when distillation helps (limited "
  "supervision, strong teacher, rare categories); (3) free confidence-based escalation that reaches teacher-level "
  "quality while the teacher handles only 30% of questions; (4) evidence of forgetting on a second benchmark and a "
  "zero-cost fix.")
p("<b>Limitations stated openly in the paper:</b> small test set (429 questions, so 95% intervals are about ±5 closed / "
  "±6 open); the decision to add on-policy KD was informed by test results; “held-out” categories may still appear in "
  "instruction data; prior-work rows use their own prompts; AgMMU tested only as multiple choice; confidence does not "
  "detect new diseases; CPU inference still 5.3 s per question.")
p("<b>Before submission:</b> supervisor review, final author list and affiliation, choice of venue (check its page "
  "limit). Optional additions: timing on a real low-cost device and a small expert check of answers. At camera-ready, "
  "the code should be made public or linked.")

h("11. Where the thesis stands")
t([
    ["Objective (synopsis)", "Status"],
    ["1. Study lightweight LLMs, small language models and compression for smart agriculture",
     "Done (old guide, literature reviews, and the distillation / LoRA / quantization experiments)"],
    ["2. Develop a lightweight LLM framework with cross-modal adaptive monitoring",
     "Lightweight model and confidence monitoring done; cross-modal fusion not yet done"],
    ["3. Test on benchmark datasets and edge hardware",
     "Two benchmarks done; speed measured on GPU and CPU; real edge device still to do"],
    ["4. Compare with existing models on accuracy, size, latency and memory", "Done"],
], [0.5, 0.5])
p("<b>Honest assessment:</b> paper 1 is ready after supervisor review. The thesis is not complete: the "
  "“cross-modal” part of the title is still missing, and it is the core of paper 2.")

h("12. Plans for papers 2–4 (designed, not yet run)")
t([
    ["Paper", "Idea", "Main experiments"],
    ["2 — Cross-modal adaptive monitoring",
     "Build AgMMU-Ctx: AgMMU questions already include the grower’s text, species, county and date; we add the 14 days "
     "of weather before each question. Test whether context helps and fuse it adaptively.",
     "Which inputs help (photo / text / metadata / weather); a small learned gate that weights each input per question; "
     "deliberately corrupted inputs to test whether the gate stops trusting bad data; run extra passes only when the "
     "photo-only answer is unsure."],
    ["3 — Detecting new diseases",
     "Paper 1 showed confidence is at chance for unseen diseases. Add a proper novelty detector.",
     "Post-hoc detectors on the student’s features; a small trained detector; a three-way router "
     "(answer / ask teacher / flag “possibly new” for an expert)."],
    ["4 — Adaptive compute (short)", "1 tile is almost as good as 4 and twice as fast on CPU.",
     "Three-tier cascade: 1 tile → 4 tiles → teacher; image-token reduction on CPU."],
], [0.2, 0.38, 0.42])
p("Recommended order: paper 2 first (it completes the thesis title and needs only inference, about 6–10 GPU-hours), "
  "then paper 3, then paper 4 if time allows.")

h("13. Next steps")
b("Supervisor review of paper 1; fix authors and venue; submit.",
  "After approval, add the F08 result (backbone + small in-domain data explain the gain) to the paper in 2–3 sentences.",
  "Keep the HPC booking renewed (15 days at a time); the raw outputs of F06/F07 and a backup of all models are already "
  "on the Mac and Google Drive.",
  "Start paper 2 (AgMMU-Ctx and cross-modal fusion).",
  "Time the student on a real low-cost device (e.g. Jetson or Raspberry Pi).",
  "Write the thesis chapters from the papers.")

# ---------------------------------------------------------------------------------------------
part("Appendix")
h("A. Key numbers at a glance")
t([
    ["What", "Number"],
    ["Student open F1 (0.9B, SFT, 3 seeds)", "41.8 (base paper 28.7; Agri-LLaVA-7B 30.8)"],
    ["Student closed accuracy", "87.7% (base paper 85.9%; Agri-LLaVA 89.3%)"],
    ["Teacher (8.3B, LoRA)", "92.2% / 47.9 F1"],
    ["Error detection from free confidence", "AUROC 0.88"],
    ["Student + 30% escalation vs teacher alone", "68.4 vs 69.2 VQA score (not significantly different)"],
    ["Memory: student vs teacher", "1.0–1.9 GB vs 15.6 GB (8–15× less)"],
    ["CPU time per question (1 tile, 4 cores)", "5.3 s"],
    ["AgMMU: before training → after → after WiSE-FT", "63.8% → 46–51% → 62.3%"],
    ["Deployed system, gap closed with 30% escalation", "73% (VQA-Bench), 59% (AgMMU)"],
    ["Training data ablation (F08)", "VQA train only (5 epochs) = full data: 88.3% / 43.1 vs 87.7% / 41.8 (not significant)"],
    ["Training compute", "About 68 GPU-slice hours (paper) + about 13 slice-hours (F08)"],
], [0.5, 0.5])
h("B. Glossary" if COMBINED else "B. Glossary (terms not in the old guide)")
t([
    ["Term", "Meaning"],
    ["Closed / open question", "Yes/no (or short fixed) question vs free-text question"],
    ["Token F1", "Word overlap between the model’s answer and the expert answer, 0–100"],
    ["VQA score", "Average per-question score: 1/0 for closed, F1 for open"],
    ["Zero-shot", "Using a model as downloaded, with no training on our data"],
    ["SFT", "Supervised fine-tuning on the correct answers"],
    ["Offline / on-policy KD", "Distillation on the correct answers only / also on the student’s own answers"],
    ["CB weighting", "Larger training weight for rare categories"],
    ["Escalation / cascade", "Sending low-confidence questions from the small model to the big one"],
    ["AUROC / AURC", "How well confidence separates right from wrong answers / error rate vs share of answers kept"],
    ["WiSE-FT", "Averaging original and fine-tuned weights to undo forgetting"],
    ["Paired bootstrap", "Resampling test questions to check whether a difference is real"],
    ["Seed", "The random starting point of a training run"],
    ["MIG slice", "An isolated part of an H100 GPU (we used about 40 GB)"],
    ["PBS, workq, cpuq", "The HPC job system and its GPU and CPU queues"],
], [0.28, 0.72])
h("C. Where to find things")
t([
    ["Item", "Location in the repository"],
    ["Final paper (anonymous and named)", "agrivlm/paper/final/"],
    ["Experiment log and protocol", "docs/EXPERIMENT_LOG.md, agrivlm/PLAN.md"],
    ["HPC guide and rules", "docs/HPC_GUIDE.md, docs/NITJ_HPC_User_Manual_v2.pdf"],
    ["Designs for papers 2–4", "docs/NEXT_PAPERS.md"],
    ["Short progress report", "reports/Progress_Report_H100_Experiments.docx / .pdf"],
    ["Presentations (25- and 16-slide)", "presentation/deck/, presentation/deck-short/"],
    ["Background guide (basics)", "literature/Lightweight_LLM_Guide_FINAL.docx"],
    ["Detailed report and combined report", "reports/Detailed_Work_Report.*, reports/Complete_Report_Concepts_and_Work.*"],
    ["Their generator", "reports/make_detailed_report.py (+ reports/report_extra.py); add \"combined\" for the combined file"],
], [0.4, 0.6])

if COMBINED:
    def _g(m):
        return "Part I, " + " and ".join(dict.fromkeys(GUIDE_TO_PART1.get(c, c) for c in re.findall(r"C\d+", m.group(0))))
    SEC3 = {"3.1": "I.5", "3.2": "I.10", "3.3": "I.7", "3.4": "I.12", "3.5": "I.14", "3.6": "I.15", "3.7": "I.16", "3.8": "I.17"}
    def _fix(x):
        if not isinstance(x, str):
            return x
        x = re.sub(r"Section (3\.[1-8])", lambda m: "Part I, " + SEC3[m.group(1)], x)
        return re.sub(r"Guide C\d+(?:, C\d+)*", _g, x)
    C = [tuple(_fix(v) if not isinstance(v, list) else [[_fix(c) for c in r] if isinstance(r, list) else _fix(r) for r in v] for v in item) for item in C]

# =============================================================================================
# Rendering
GREEN = (0x1F, 0x4E, 0x79)  # navy, same accent as the slides
HEX = "#1F4E79"


def strip_tags(s):
    return re.sub(r"<[^>]+>", "", s).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def add_runs(par, text, size=11):
    parts = re.split(r"(</?b>|</?i>)", text)
    bold = ital = False
    for part_ in parts:
        if part_ == "<b>": bold = True
        elif part_ == "</b>": bold = False
        elif part_ == "<i>": ital = True
        elif part_ == "</i>": ital = False
        elif part_:
            r = par.add_run(strip_tags(part_))
            r.bold, r.italic = bold, ital
            r.font.size = Pt(size)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def heads():
    return [x[1] for x in C if x[0] in ("part", "h")]


def build_docx(path):
    d = Document()
    for s in d.sections:
        s.top_margin = s.bottom_margin = Cm(2.2)
        s.left_margin = s.right_margin = Cm(2.3)
    st = d.styles["Normal"]
    st.font.name = "Calibri"; st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(5)
    tp = d.add_paragraph(); tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = tp.add_run(TITLE); r.bold = True; r.font.size = Pt(20); r.font.color.rgb = RGBColor(*GREEN)
    for i, line in enumerate(SUBTITLE):
        q = d.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = q.add_run(line); rr.font.size = Pt(11 if i == 0 else 9.5); rr.italic = i > 0
    W = 16.4
    for item in C:
        kind = item[0]
        if kind == "part":
            hh = d.add_heading(item[1], level=1)
            for r in hh.runs: r.font.color.rgb = RGBColor(*GREEN); r.font.size = Pt(16)
        elif kind == "h":
            hh = d.add_heading(item[1], level=2)
            for r in hh.runs: r.font.color.rgb = RGBColor(*GREEN); r.font.size = Pt(13)
        elif kind == "h3":
            hh = d.add_heading(item[1], level=3)
            for r in hh.runs: r.font.color.rgb = RGBColor(0x33, 0x33, 0x33); r.font.size = Pt(11.5)
        elif kind == "p":
            add_runs(d.add_paragraph(), item[1])
        elif kind == "b":
            for it in item[1]:
                add_runs(d.add_paragraph(style="List Bullet"), it)
        elif kind == "toc":
            for x in C:
                if x[0] == "part":
                    add_runs(d.add_paragraph(), "<b>" + x[1] + "</b>")
                elif x[0] == "h" and x[1] != "Contents":
                    q = d.add_paragraph(); q.paragraph_format.left_indent = Cm(0.8)
                    q.paragraph_format.space_after = Pt(1); add_runs(q, x[1], 10)
        elif kind == "box":
            tb = d.add_table(rows=1, cols=1); tb.style = "Table Grid"
            c = tb.cell(0, 0); c.text = ""; add_runs(c.paragraphs[0], item[1], 10.5); shade(c, "E8EFF6")
            d.add_paragraph()
        elif kind == "f":
            q = d.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
            q.add_run().add_picture(item[1], width=Cm(item[3]))
            cp = d.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rr = cp.add_run(item[2]); rr.italic = True; rr.font.size = Pt(9)
        elif kind == "t":
            rows, widths = item[1], item[2]
            tb = d.add_table(rows=len(rows), cols=len(rows[0])); tb.style = "Table Grid"
            tb.autofit = False
            for i, row in enumerate(rows):
                for j, txt in enumerate(row):
                    cell = tb.cell(i, j); cell.text = ""
                    if widths: cell.width = Cm(W * widths[j])
                    run = cell.paragraphs[0].add_run(strip_tags(txt))
                    run.font.size = Pt(9.5); run.bold = (i == 0)
                    if i == 0: shade(cell, "DCE6F0")
            d.add_paragraph()
    d.save(path)


def build_pdf(path):
    sup = "/System/Library/Fonts/Supplemental/"
    pdfmetrics.registerFont(TTFont("Body", sup + "Arial Unicode.ttf"))
    pdfmetrics.registerFont(TTFont("BodyB", sup + "Arial Bold.ttf"))
    pdfmetrics.registerFont(TTFont("BodyI", sup + "Arial Italic.ttf"))
    pdfmetrics.registerFont(TTFont("BodyBI", sup + "Arial Bold Italic.ttf"))
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    registerFontFamily("Body", normal="Body", bold="BodyB", italic="BodyI", boldItalic="BodyBI")
    nav = colors.HexColor(HEX)
    body = ParagraphStyle("b", fontName="Body", fontSize=10.5, leading=15, spaceAfter=6)
    partst = ParagraphStyle("pt", fontName="BodyB", fontSize=17, leading=21, textColor=nav, spaceAfter=10)
    hst = ParagraphStyle("h", fontName="BodyB", fontSize=13, leading=16, textColor=nav, spaceBefore=10,
                         spaceAfter=5, keepWithNext=1)
    h3st = ParagraphStyle("h3", fontName="BodyB", fontSize=11, leading=14, textColor=colors.HexColor("#333333"),
                          spaceBefore=6, spaceAfter=3, keepWithNext=1)
    title = ParagraphStyle("t", fontName="BodyB", fontSize=24, leading=29, alignment=1, textColor=nav, spaceAfter=10)
    sub0 = ParagraphStyle("s0", fontName="Body", fontSize=12.5, leading=17, alignment=1, spaceAfter=14)
    sub = ParagraphStyle("s", fontName="BodyI", fontSize=10, leading=14, alignment=1, spaceAfter=6)
    cellst = ParagraphStyle("c", fontName="Body", fontSize=9, leading=11.5)
    cellh = ParagraphStyle("ch", parent=cellst, fontName="BodyB")
    tocp = ParagraphStyle("tp", parent=body, fontName="BodyB", spaceBefore=4, spaceAfter=1)
    toch = ParagraphStyle("th", parent=body, fontSize=10, leading=13, leftIndent=14, spaceAfter=0)
    cap = ParagraphStyle("cap", parent=body, fontName="BodyI", fontSize=9, leading=12, alignment=1)
    boxst = ParagraphStyle("bx", parent=body, fontSize=10, leading=14)

    story = [Spacer(1, 5 * cm), Paragraph(TITLE, title), Paragraph(SUBTITLE[0], sub0)]
    for line in SUBTITLE[1:]:
        story.append(Paragraph(line, sub))
    W = 16.4 * cm
    first_part = True
    for item in C:
        kind = item[0]
        if kind == "part":
            story += [PageBreak(), Paragraph(item[1], partst)]
            first_part = False
        elif kind == "h":
            story += [CondPageBreak(7 * cm), Paragraph(item[1], hst)]
        elif kind == "h3":
            story += [CondPageBreak(4 * cm), Paragraph(item[1], h3st)]
        elif kind == "p":
            story.append(Paragraph(item[1], body))
        elif kind == "b":
            story.append(ListFlowable([ListItem(Paragraph(i, body), leftIndent=12) for i in item[1]],
                                      bulletType="bullet", start="•", leftIndent=12))
        elif kind == "toc":
            for x in C:
                if x[0] == "part":
                    story.append(Paragraph(x[1], tocp))
                elif x[0] == "h" and x[1] != "Contents":
                    story.append(Paragraph(x[1], toch))
        elif kind == "box":
            tb = Table([[Paragraph(item[1], boxst)]], colWidths=[W])
            tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E8EFF6")),
                                    ("LINEBEFORE", (0, 0), (0, -1), 3, nav),
                                    ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 6),
                                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
            story += [tb, Spacer(1, 8)]
        elif kind == "f":
            iw, ih = ImageReader(item[1]).getSize()
            w = item[3] * cm
            story.append(KeepTogether([Spacer(1, 4), Image(item[1], width=w, height=w * ih / iw),
                                       Paragraph(item[2], cap), Spacer(1, 6)]))
        elif kind == "t":
            rows, widths = item[1], item[2]
            ncol = len(rows[0])
            cw = [W * x for x in widths] if widths else [W / ncol] * ncol
            data = [[Paragraph(x, cellh if i == 0 else cellst) for x in r] for i, r in enumerate(rows)]
            tb = Table(data, colWidths=cw, repeatRows=1)
            tb.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9AA5B1")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            story += [Spacer(1, 3), KeepTogether([tb]) if len(rows) <= 12 else tb, Spacer(1, 9)]
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm,
                            topMargin=2.2 * cm, bottomMargin=2.2 * cm, title=TITLE, author="Lovepreet Sharma")

    def footer(c, dd):
        if dd.page == 1:
            return
        c.setFont("Body", 8.5); c.setFillColor(colors.grey)
        c.drawCentredString(A4[0] / 2, 1.2 * cm, f"{'Complete report' if COMBINED else 'Detailed work report'} · page {dd.page}")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


build_docx(OUT + ".docx")
build_pdf(OUT + ".pdf")
print("done")
