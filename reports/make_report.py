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

("h", "3. What we did, step by step"),
("p", "<b>Step 1 — Baselines.</b> We first tested existing models without any training (“zero-shot”). They "
      "were weak on open questions (about 10–11 F1), which showed that training on farm data is necessary. "
      "<b>Why:</b> to know the starting point and to prove that the later gains come from our training."),
("p", "<b>Step 2 — The big “teacher” model.</b> We fine-tuned Qwen2.5-VL-7B (8.3 B parameters) with LoRA on "
      "the farm data (about 6 hours on the H100). It reached <b>92.2% closed accuracy and 47.9 open F1</b>. "
      "<b>Why:</b> a strong big model is needed both as the “cloud expert” in the final system and as the "
      "teacher for distillation."),
("p", "<b>Step 3 — The small “student” model.</b> We fine-tuned InternVL3-1B (0.9 B parameters) on the same "
      "data. It reached <b>87.7% / 41.8 F1</b>. On free-text (open) answers it is <b>much better</b> than two "
      "published systems (41.8 vs. 28.7 F1 for Farm-LightSeek and 30.8 for Agri-LLaVA-7B), and on yes/no "
      "(closed) questions it is in the same range (87.7% vs. 85.9% and 89.3%), while being much smaller "
      "than Agri-LLaVA-7B. <b>Why:</b> the thesis goal is a lightweight model; its language part (Qwen2.5-0.5B) "
      "is the same as in our base paper, Farm-LightSeek, so the comparison is fair."),
("p", "<b>Step 4 — Knowledge distillation (teaching the small model from the big one).</b> We tried 8 "
      "versions of distillation (different loss functions, with and without class balancing), and also "
      "“on-policy” distillation where the teacher corrects the student’s own answers. Result: with the full "
      "training data, <b>distillation did not beat normal training</b>. But in a harder setting with less "
      "supervision (20% of disease categories removed from training), on-policy distillation significantly "
      "helped on the remaining categories (closed 83.3 → 89.1%, open F1 40.7 → 44.3). With only 10% of the "
      "training images it did not help, because the teacher itself became weak. <b>Why:</b> distillation was "
      "the main compression idea in our base paper and synopsis, so we had to test properly whether it really helps."),
("p", "<b>Step 5 — Confidence monitoring and escalation (the “adaptive monitoring” part).</b> We measured how "
      "confident the student is in each answer. Low confidence predicts mistakes very well "
      "(<b>AUROC 0.88</b>). If we send only the <b>30% least-confident questions</b> to the teacher, the "
      "combined system scores 68.4 — statistically the same as the teacher alone (69.5) and well above "
      "sending a random 30% (65.9) — while the big model handles less than one third of the questions. "
      "(Score = average per-question score over closed and open questions.) <b>Why:</b> a small model will "
      "always make some mistakes; a safe system must know which answers to trust. This is the “adaptive "
      "monitoring” part of the thesis title."),
("p", "<b>Step 6 — Cost and speed.</b> The student needs 1.9 GB of memory (1.0 GB when compressed to 4-bit) "
      "versus 15.6 GB for the teacher. On 4 CPU cores (no GPU) it needs about 12 seconds per question; looking "
      "at one image tile instead of four brings this to <b>about 5 seconds</b> with only a very small loss "
      "(−0.5 closed accuracy, −1.3 open F1). <b>Why:</b> “lightweight” must be shown with real memory and "
      "speed numbers, which our base paper did not report."),
("p", "<b>Step 7 — Testing on new data and fixing “forgetting”.</b> On the AgMMU benchmark, fine-tuning made the "
      "student <b>forget</b> general knowledge (63.8% → 46–51%). We fixed this with <b>WiSE-FT</b>: mixing the "
      "weights of the original and fine-tuned model 50/50 (no extra training). This brings AgMMU back to "
      "<b>62.3%</b> (original model: 63.8%) and keeps closed accuracy (88.3%); open F1 drops from 42.1 to 37.4, "
      "which is still well above the published systems (3 seeds). Training the student with LoRA instead "
      "forgets less (59.9%) but also learns less (38.1 open F1). <b>Why:</b> results on one dataset are not "
      "enough; a real farm assistant gets new kinds of questions, so we had to test on unseen data."),
("p", "<b>Step 8 — Second opinion with an AI judge.</b> Word-overlap scores (F1) can be unfair to correct "
      "answers written differently, so we also had a separate model (phi-4) grade the answers. We checked that "
      "the judge is reliable, and it <b>confirmed all our conclusions</b>. <b>Why:</b> reviewers often doubt "
      "word-overlap scores; an independent judge removes that doubt."),
("p", "<b>Step 9 — Paper.</b> Everything was written up as an 8-page IEEE-style conference paper "
      "(anonymous submission version and camera-ready version are ready). Every number in the paper is "
      "regenerated automatically from the saved result files."),

("h", "4. Main results at a glance"),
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
("h", "5. Why this matters (significance)"),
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

("h", "6. Ideas that did not help (also reported)"),
("b", [
  "Bigger image resolution / unfreezing the vision part: better on validation, no gain on test.",
  "A learned router for escalation: no better than the simple confidence rule.",
  "8-bit CPU compression: about 3× faster but loses 5–10 points, so not recommended.",
  "Training the student with LoRA: forgets less but learns less than full training + WiSE-FT.",
  "Distillation with very little data (10% of images): no gain, because the teacher is also weak then.",
  "Confidence does not work for completely unseen disease categories (AUROC ≈ 0.5) — an open problem for "
  "the next paper.",
]),

("h", "7. Are we ready to submit? (honest assessment)"),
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
("h", "8. Current status and next steps"),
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
("h", "9. Simple glossary"),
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
