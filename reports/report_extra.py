"""Extra content for make_detailed_report.py.

add_concepts  - Part I of the combined report: every concept the work uses, explained from the ground up.
                Most sections are adapted from literature/Lightweight_LLM_Guide_FINAL.docx (sections C1-C4, C6-C8,
                C12, C14-C16, C20, C22), edited to the concepts actually used, each followed by "In our work".
add_finetuning - Part B section 8: how the student and the teacher were fine-tuned, step by step.
add_f08       - Part C: follow-up experiment 08, the training-data ablation (December 2026).
"""

# Guide section -> Part I section (used to rewrite "Guide Cn" references in the combined report)
GUIDE_TO_PART1 = {"C1": "I.1", "C2": "I.2", "C3": "I.6", "C4": "I.6", "C6": "I.7", "C7": "I.8", "C8": "I.9",
                  "C12": "I.11", "C14": "I.5", "C15": "I.3", "C16": "I.4", "C20": "I.12", "C21": "I.13",
                  "C22": "I.13"}


def add_concepts(part, h, h3, p, b, t, box):
    part("Part I — The concepts behind the work")
    p("This part explains every idea the work relies on, from the ground up, so that the rest of the report can be "
      "read without other sources. Most sections are taken from the earlier basics guide "
      "(<i>literature/Lightweight_LLM_Guide_FINAL.docx</i>), shortened to the concepts we actually used; the others "
      "are new. Each section ends with a shaded note saying how the idea was used in our work.")
    p("Concepts from the guide that we did <b>not</b> use are left out: pruning, feature- and relation-based "
      "distillation, preference distillation, mixture of experts, prompt tuning, foundation-model linear probing and "
      "synthetic training data. Cross-modal fusion is the subject of the planned paper 2 (Part E) and is not used "
      "yet.")

    # I.1 -----------------------------------------------------------------------------------
    h("I.1 Why big models do not fit on small devices")
    p("A neural network is a very large collection of numbers called parameters (or weights). A “7-billion-parameter "
      "model” contains seven billion of them. Training finds good values for those numbers; inference runs an input "
      "through them. Every parameter must be in memory while the model runs, which gives one rule that governs the "
      "whole field:")
    p("<b>Memory needed ≈ number of parameters × bytes per parameter.</b>")
    t([
        ["Precision", "Bytes per parameter", "7B model", "1B model", "0.5B model"],
        ["FP32 (full)", "4", "28 GB", "4 GB", "2 GB"],
        ["FP16 / BF16 (half)", "2", "14 GB", "2 GB", "1 GB"],
        ["INT8", "1", "7 GB", "1 GB", "0.5 GB"],
        ["INT4", "0.5", "3.5 GB", "0.5 GB", "0.25 GB"],
    ], [0.28, 0.2, 0.17, 0.17, 0.18])
    p("A typical farm edge computer, such as an NVIDIA Jetson Orin Nano, has 8 GB shared between the CPU, the GPU and "
      "the operating system, so realistically 4–6 GB is left for the model. A 7B model in half precision (14 GB) does "
      "not load at all; a 1B model fits comfortably.")
    p("Memory for the weights is not the only cost. While the model runs it also needs memory for intermediate "
      "values (activations, including the cache of past tokens that grows with the length of the answer), and every "
      "answer costs computation, which decides speed and power use.")
    box("<b>In our work.</b> We measured these costs directly: the 8.3B teacher needs 15.6 GiB of GPU memory in BF16; "
        "the 0.94B student needs 1.9 GiB in BF16 and 1.0 GiB with 4-bit weights, which fits 4–8 GB edge devices "
        "(Section E6).")

    # I.2 -----------------------------------------------------------------------------------
    h("I.2 Small language models")
    p("There is no formal definition, but papers use these size bands:")
    t([
        ["Band", "Parameters", "Where it runs", "Capability"],
        ["Standard", "7B – 70B", "One or more server GPUs", "Strong general reasoning and dialogue"],
        ["Small (SLM)", "1B – 3B", "High-end phone, Jetson Orin", "Good on narrow, well-defined tasks"],
        ["Sub-billion", "under 1B", "Modest edge hardware", "Narrow tasks only; needs domain-specific training"],
    ], [0.18, 0.17, 0.3, 0.35])
    p("A small model is not just a weaker large one. A large model is a generalist and spends its parameters on "
      "everything from medicine to programming. If a model will only be asked about crop pests and diseases, its "
      "limited capacity can be spent on that alone. <b>Narrowing the task buys back the capability that shrinking the "
      "model takes away.</b>")
    p("What small models lose is also real: they are weaker at multi-step reasoning, they hallucinate more and more "
      "confidently, and they are brittle on inputs unlike their training data.")
    box("<b>In our work.</b> The student (0.94B) is in the sub-billion band; its language part is Qwen2.5-0.5B, the "
        "same as the base paper’s. The narrow-task bet worked: open-answer F1 went from 10.5 untrained to 41.8 after "
        "farm training. The weaknesses also showed up: the specialised model forgot general knowledge (F04) and "
        "cannot tell when a disease is new (E5).")

    # I.3 -----------------------------------------------------------------------------------
    h("I.3 How a language model is made to see")
    p("A language model reads tokens, which are vectors standing for pieces of words; it has no notion of an image. "
      "A vision-language model turns an image into something that looks to the language model like tokens it "
      "already understands. Almost every such model follows the same three-part recipe, made popular by LLaVA:")
    b("<b>Vision encoder.</b> A Vision Transformer (ViT) cuts the image into a grid of small patches (e.g. 14×14 "
      "pixels), treats each patch as a token and passes them through transformer layers. The output is one vector per "
      "image region. The encoder is pre-trained on huge numbers of image–text pairs, so its vectors already relate to "
      "language.",
      "<b>Connector (projector).</b> A small trainable module, usually a two-layer MLP, translates the image vectors "
      "into the size the language model expects.",
      "<b>Language model.</b> The translated image vectors are placed in the input sequence exactly like word tokens, "
      "followed by the question. The language model then simply predicts the answer word by word.")
    p("Because high-resolution images would give too many patches, modern models cut a large photo into several tiles "
      "and/or merge neighbouring patches before they reach the language model.")
    box("<b>In our work.</b> The student, InternVL3-1B, has a 300M-parameter InternViT encoder, an MLP projector and "
        "the Qwen2.5-0.5B language model. A photo is cut into up to four 448×448 tiles chosen to fit its shape, plus "
        "one small thumbnail of the whole image; each tile becomes 256 visual tokens. The teacher, Qwen2.5-VL-7B, "
        "reads the image at its own resolution, limited to 512·28² pixels (at most 512 visual tokens).")

    # I.4 -----------------------------------------------------------------------------------
    h("I.4 Two-stage training: alignment, then instruction tuning")
    p("Vision-language models are normally trained in two stages. <b>Stage 1, feature alignment:</b> the vision "
      "encoder and the language model are frozen and only the connector is trained, on many image–caption pairs, so "
      "that it learns to translate. <b>Stage 2, instruction tuning:</b> the language model is also trained (fully or "
      "with LoRA) on images paired with realistic questions and good answers, which turns a captioning system into one "
      "that can answer questions. Farm-LightSeek and Agri-LLaVA build an agricultural dataset for each stage.")
    box("<b>In our work.</b> Both our models were already through both stages on general data when we downloaded "
        "them. We therefore skipped the 59 GB agricultural alignment set and did only a stage-2-style agricultural "
        "fine-tuning (Section 8).")

    # I.5 -----------------------------------------------------------------------------------
    h("I.5 Fine-tuning: full fine-tuning and LoRA")
    p("<b>Supervised fine-tuning (SFT)</b> means training a pre-trained model further on examples of the task with "
      "the correct answers. The model sees the photo and question and is trained to produce the expert answer word by "
      "word (cross-entropy loss).")
    p("<b>Full fine-tuning</b> updates all chosen weights. It is the most flexible, but for every trained parameter "
      "the optimiser also stores a gradient and two running averages, so training needs about three to four times "
      "the model’s own memory.")
    p("<b>LoRA (low-rank adaptation)</b> makes fine-tuning cheaper. The change needed to specialise a model is much "
      "simpler than the model itself, so LoRA freezes the original weights and learns a thin correction next to each "
      "weight matrix: two small matrices A (size d × r) and B (r × d) whose product has the shape of the full change. "
      "The rank r is small.")
    t([
        ["Rank r", "Numbers trained per 4096×4096 matrix", "Reduction"],
        ["Full fine-tuning", "16,777,216", "1×"],
        ["r = 64", "524,288", "32×"],
        ["r = 16", "131,072", "128×"],
    ], [0.3, 0.45, 0.25])
    p("Usually well under 1% of the parameters are trained, at quality close to full fine-tuning, and the learned "
      "adapter is small enough to keep separate from the base model. Note the difference from compression: "
      "compression makes a model cheaper to <i>run</i>; LoRA makes it cheaper to <i>train</i>.")
    box("<b>In our work.</b> The student was fully fine-tuned (634M trainable parameters, vision encoder frozen); the "
        "teacher was fine-tuned with LoRA (rank 64), because full fine-tuning of 8.3B parameters does not fit in one "
        "40 GB GPU slice. We also tried LoRA on the student (F06). Section 8 describes the procedure step by step.")

    # I.6 -----------------------------------------------------------------------------------
    h("I.6 Knowledge distillation and soft targets")
    p("Knowledge distillation (Hinton et al., 2014) trains a small model, the <b>student</b>, to imitate a large "
      "model that works well, the <b>teacher</b>, instead of learning only from the correct labels.")
    p("Why imitation can beat labels: suppose the correct label for a tomato-leaf photo is “early blight”. The hard "
      "label says early blight = 1 and everything else = 0, so the similar-looking late blight is punished exactly as "
      "much as “healthy”. The teacher instead gives a spread of confidences:")
    t([
        ["Class", "Teacher probability", "What it tells the student"],
        ["Early blight", "0.72", "The answer"],
        ["Late blight", "0.21", "Looks very similar — a plausible confusion"],
        ["Septoria leaf spot", "0.05", "Somewhat similar"],
        ["Healthy", "0.001", "Not similar at all"],
    ], [0.3, 0.25, 0.45])
    p("These <b>soft targets</b> carry knowledge that is invisible in the label (sometimes called dark knowledge): "
      "which answers resemble each other. Because a confident teacher puts almost all probability on one answer, the "
      "outputs are often softened with a <b>temperature</b> T before comparison (T &gt; 1 flattens the distribution). "
      "The student is usually trained on a mix of the normal label loss and the distillation loss.")
    box("<b>In our work.</b> We used token-level distillation: at every word of the answer, the student’s "
        "probabilities for the next token are pulled towards the teacher’s, over the vocabulary both models share. "
        "The loss is the normal cross-entropy plus a divergence (I.8), with temperature T = 1 (no softening). With "
        "the full training data this gave no gain; with limited data it helped significantly (E4, E4b, E7).")

    # I.7 -----------------------------------------------------------------------------------
    h("I.7 White-box distillation and the teacher cache")
    p("<b>White-box</b> distillation is possible when the teacher’s weights and output probabilities are available, "
      "as with open models. <b>Black-box</b> distillation is the only option when the teacher is a commercial service "
      "that returns text only: the student can then only be trained on the teacher’s written answers.")
    p("Matching probability distributions needs the teacher’s probabilities for every possible next token at every "
      "answer position. If teacher and student do not fit on the GPU together, the teacher can be run once and its "
      "most likely tokens stored — a <b>teacher cache</b>.")
    box("<b>In our work.</b> Our teacher is an open model, so we used white-box distillation. The 16 GB teacher and "
        "the student being trained do not fit together in one 40 GB slice, so the teacher was run once over all "
        "training answers and its 64 most likely tokens per position were saved (401 MB, 98.3% of its probability "
        "mass; the rest is spread evenly). We also checked that teacher and student give the same id to every shared "
        "token (0–151,664).")

    # I.8 -----------------------------------------------------------------------------------
    h("I.8 Forward, reverse and skew KL divergence")
    p("Distilling a model that writes text is harder than distilling a classifier: at every position it chooses among "
      "about 150,000 tokens, and there are many valid ways to phrase an answer. A small student cannot copy all of "
      "the teacher’s options, and the loss function decides how it fails. The KL divergence measures how different "
      "two probability distributions are, and its direction matters:")
    b("<b>Forward KL</b>, KL(teacher ‖ student) — the classic choice. It punishes the student wherever the teacher "
      "gives probability and the student does not, so the student spreads its probability to cover everything the "
      "teacher might say. A student too small to cover it all puts probability between the teacher’s options, which "
      "can produce fluent but wrong text (mode-covering).",
      "<b>Reverse KL</b>, KL(student ‖ teacher) — proposed by MiniLLM (ICLR 2024). It punishes the student wherever "
      "it gives probability that the teacher does not, so the student concentrates on answers the teacher really "
      "supports and may ignore some valid ones (mode-seeking): narrower but more truthful.",
      "<b>Skew KL and skew reverse KL</b> — proposed by DistiLLM (ICML 2024). One distribution is replaced by a "
      "mixture of the two (for example α·teacher + (1 − α)·student), which keeps the loss numerically stable and "
      "softens the extremes of the two directions.")
    box("<b>In our work.</b> We compared all four (forward, reverse, skew with α = 0.1, skew reverse), each with and "
        "without class-balanced weights (I.10). Reverse KL with class-balanced weights was fixed in advance as our "
        "main method. With full training data none beat plain fine-tuning, and the fixed-in-advance version was "
        "significantly worse on yes/no questions (E4).")

    # I.9 -----------------------------------------------------------------------------------
    h("I.9 Off-policy and on-policy distillation")
    p("<b>Off-policy</b> distillation trains on fixed text, such as the correct answers or teacher outputs prepared "
      "once in advance. It is cheap, but it causes <b>exposure bias</b>: at test time the student continues from its "
      "own previous words, which drift away from the training text, and it never practised recovering from its own "
      "mistakes.")
    p("<b>On-policy</b> distillation lets the student write its own answers during training and has the teacher "
      "score them, so it practises exactly the situations it will meet. It costs more, because new text has to be "
      "generated (GKD, Agarwal et al., ICLR 2024; DistiLLM reduces the cost by reusing earlier student outputs).")
    box("<b>In our work.</b> Our offline distillation is off-policy (teacher-forced on the correct answers). For "
        "on-policy distillation we did the generation once: the fine-tuned student wrote one answer to every training "
        "prompt (sampling at temperature 1), the teacher scored these answers into a second cache, and a fresh student "
        "was trained on the correct answers plus its own answers. This version gave the best average student and "
        "helped significantly when part of the training data was removed (E4c, E4b).")

    # I.10 ----------------------------------------------------------------------------------
    h("I.10 Class-balanced weighting")
    p("The benchmark has 102 pest and disease categories; some appear often and some only a few times, so a model can "
      "neglect the rare ones. Class-balanced weighting (Cui et al., CVPR 2019) gives training examples of rare "
      "categories a larger weight: a category with n examples gets weight (1 − β)/(1 − βⁿ). With β close to 1 this "
      "approaches inverse frequency; with β = 0 all weights are equal.")
    box("<b>In our work.</b> β = 0.999, weights normalised to an average of 1; instruction turns (no category) get "
        "weight 1. It lowered yes/no accuracy in three of five pairs, so it did not help on its own (E4).")

    # I.11 ----------------------------------------------------------------------------------
    h("I.11 Quantization: storing numbers in fewer bits")
    p("Quantization stores each weight with fewer bits — 8 or 4 instead of 16 or 32 — much like rounding 3.14159265 "
      "to 3.14. Going from 16 to 4 bits shrinks the weights about four times, often at a small cost in accuracy. "
      "<b>Post-training quantization</b> rounds the weights of a finished model and needs no retraining, which is why "
      "it is the usual first step for edge deployment. Transformers are sensitive to it because a few very large "
      "values (outliers) stretch the range that the few available levels must cover; formats such as NF4 and "
      "per-channel scaling reduce this problem.")
    box("<b>In our work.</b> Two post-training methods: 4-bit NF4 weights on the GPU (bitsandbytes), which brought the "
        "student to 1.03 GiB, and dynamic int8 on the CPU (PyTorch), which was three times faster than full precision "
        "with one image tile (1.8 s vs 5.3 s per question) but lost 5–10 points, so we do not recommend it (E6, F03).")

    # I.12 ----------------------------------------------------------------------------------
    h("I.12 Edge, cloud, and escalating hard questions")
    p("Edge computing means computing on or near the device that captured the data instead of on a remote server. "
      "Agriculture needs it because farmland often has poor connectivity, some decisions must be fast, uploading many "
      "high-resolution photos is expensive, and growers may not want their data to leave the farm.")
    t([
        ["Device", "Memory", "Rough capability"],
        ["Raspberry Pi 4/5", "4–8 GB, no GPU", "Small quantized models only; slow"],
        ["Jetson Orin Nano", "8 GB shared", "Realistic target: a 1–3B model at 4-bit"],
        ["Jetson Orin NX", "8–16 GB shared", "Comfortable for a 3B model"],
    ], [0.28, 0.25, 0.47])
    p("The usual architecture combines both: a small model on the edge handles routine questions, and a large model in "
      "the cloud handles hard or ambiguous ones when a connection exists. Deciding which questions to send up needs a "
      "<b>confidence score</b>: while the small model writes its answer it already computes the probability of each "
      "word, so a confidence costs nothing extra. If the confidence is below a threshold, the question is "
      "<b>escalated</b> to the cloud model and its answer is used. The threshold is set on separate calibration data "
      "so that a chosen share of questions (for example 30%) is escalated. This idea is known in machine learning as "
      "selective prediction or a model cascade.")
    box("<b>In our work.</b> We compared four confidence scores (mean and minimum word probability, one minus "
        "uncertainty, and a type-aware score that uses the yes/no margin for closed questions). Escalating the least "
        "confident 30% of questions to the teacher gave teacher-level quality (68.4 vs 69.2, not significantly "
        "different), while 70% of questions stayed on the edge (E5).")

    # I.13 ----------------------------------------------------------------------------------
    h("I.13 How the results are measured")
    t([
        ["Measure", "What it means", "Where we used it"],
        ["Accuracy", "Share of answers that are correct", "Closed (yes/no) questions; AgMMU multiple choice"],
        ["Token F1", "Word overlap with the expert answer: the harmonic mean of precision (share of the model’s words "
                     "that are in the reference) and recall (share of reference words the model produced), 0–100",
         "Open questions (official Agri-LLaVA scorer)"],
        ["VQA score", "Average per-question score: 1/0 for closed, F1 for open", "Escalation results"],
        ["Error AUROC", "How well confidence separates wrong from right answers (0.5 = chance, 1 = perfect)",
         "Confidence scores (E5)"],
        ["AURC", "Average error rate as more and more of the most confident answers are kept (lower is better)",
         "Confidence scores (E5)"],
        ["Parameters", "Total vs trainable (report both)", "0.94B total, 634M trainable (student)"],
        ["Peak memory, latency", "GPU/CPU memory used; median (p50) and 95th-percentile (p95) time per question",
         "Deployment cost (E6, F03)"],
        ["LLM-judge accuracy", "A large independent model decides whether an answer means the same as the reference",
         "Open answers (F07)"],
    ], [0.18, 0.5, 0.32])
    box("<b>In our work.</b> Closed accuracy and open F1 are computed with the benchmark’s own scoring code, unchanged, "
        "so our numbers are comparable with published ones.")

    # I.14 ----------------------------------------------------------------------------------
    h("I.14 Forgetting and WiSE-FT")
    p("Fine-tuning a model on a narrow task can make it lose general knowledge it had before (catastrophic "
      "forgetting). WiSE-FT (Wortsman et al., CVPR 2022) fixes much of this without any extra training: the original "
      "and the fine-tuned weights are averaged, new = (1 − α) × original + α × fine-tuned. α = 1 is the fine-tuned "
      "model, α = 0 the original; values in between trade in-domain skill for general knowledge.")
    box("<b>In our work.</b> After full fine-tuning the student fell from 63.8% to 46–51% on AgMMU (real farmer "
        "questions). With α = 0.5 it recovered 62.3% while keeping 88.3% / 37.4 on VQA-Bench; this became the deployed "
        "edge model (F04–F06).")

    # I.15 ----------------------------------------------------------------------------------
    h("I.15 LLM-as-judge")
    p("Word-overlap F1 punishes correct answers phrased differently (“leaf blight” vs “blight of the leaves”). A large "
      "language model can read the question, the reference answer and the candidate answer and judge whether they "
      "carry the same key information. To be trustworthy the judge should come from a different model family than the "
      "models being judged, and it should be checked on cases with known answers.")
    box("<b>In our work.</b> phi-4 (14.7B, Microsoft) judged every open answer. It accepted the reference itself 98.2% "
        "of the time and references shuffled to the wrong question only 2.7% of the time; every conclusion stayed the "
        "same (F07).")

    # I.16 ----------------------------------------------------------------------------------
    h("I.16 Seeds, confidence intervals and the paired bootstrap")
    p("Training involves randomness (data order, initial values of new parts). A <b>seed</b> fixes it; running the "
      "same recipe with different seeds shows how much results vary by chance. With a small test set, differences of "
      "1–2 points can be luck. The <b>paired bootstrap</b> tests whether a difference between two models is real: the "
      "test questions are resampled with replacement many times, the difference is recomputed each time, and the "
      "share of resamples where it flips sign gives a p-value (p &lt; 0.05 is taken as a real difference).")
    box("<b>In our work.</b> Headline results use 3 seeds and 10,000 bootstrap resamples on seed-averaged per-question "
        "scores. With 429 test questions, 95% intervals are about ±5 points for closed accuracy and ±6 for open F1.")

    # I.17 ----------------------------------------------------------------------------------
    h("I.17 Running on an HPC cluster: GPU slices and batch jobs")
    p("A high-performance computing (HPC) cluster shares many GPUs among many users. Jobs are not run by hand; they "
      "are submitted to a <b>batch scheduler</b> (PBS) that starts them when resources are free. An NVIDIA H100 GPU can "
      "be split into isolated parts called <b>MIG slices</b> (Multi-Instance GPU), each with its own memory and share "
      "of compute.")
    box("<b>In our work.</b> All training and testing ran on the NIT Jalandhar HPC through PBS, one MIG slice at a time "
        "(usually 3g.40gb, about 40 GB; the student also fits a 1g.24gb slice, which F08 used). Section 4 lists the "
        "rules and the job tools.")


def add_finetuning(h, h3, p, b, t, box):
    h("8. How the models were fine-tuned")
    p("Both models were trained by <b>supervised fine-tuning</b> on the same agricultural data with the same loss. "
      "The student was <b>fully fine-tuned</b> with its vision encoder frozen; the teacher was fine-tuned with "
      "<b>LoRA</b>. This section goes through the procedure step by step (concepts: I.3–I.5).")
    h3("8.1 What one training example looks like")
    p("Each example is one question–answer <b>turn</b>: the photo, the question, and for multi-turn conversations the "
      "earlier turns of the same conversation. VQA-Bench questions get the instruction “Answer the question using a "
      "single word or phrase.”, because their reference answers are short; instruction-set conversations keep their "
      "long answers. The text is laid out with each model’s own chat template. The <b>target</b> is the expert answer "
      "followed by the end-of-turn token.")
    h3("8.2 How the photo enters the model")
    b("<b>Student:</b> the photo is cut into up to four 448×448 tiles, chosen to fit its shape, plus one thumbnail of "
      "the whole image. Each tile passes through the InternViT encoder and becomes 256 visual tokens, which the MLP "
      "projector maps into the language model’s input.",
      "<b>Teacher:</b> Qwen2.5-VL reads the photo at its own resolution; we capped it at 512·28² pixels (at most 512 "
      "visual tokens). Without this cap large photos ran out of GPU memory (Part D).")
    h3("8.3 The loss: predict the answer, word by word")
    p("The model predicts each answer token from everything before it (photo, question, earlier answer tokens), and "
      "the loss is the <b>cross-entropy</b> of the correct token, averaged over the answer: "
      "CE = −(1/n) × Σ over the n answer tokens of log q(correct token | photo, question, answer tokens before it). "
      "<b>Only the answer tokens are scored.</b> The photo, the "
      "question and the earlier turns are masked out (given an “ignore” label), so the model learns to answer, not "
      "to repeat the question. With distillation (I.6–I.9) a divergence to the teacher is added to this loss at each "
      "answer token.")
    h3("8.4 What is trained, and why")
    t([
        ["Part", "Size", "Student (InternVL3-1B)", "Teacher (Qwen2.5-VL-7B)"],
        ["Vision encoder", "300M (student)", "Frozen", "Frozen"],
        ["Projector / connector", "small", "Trained", "Frozen"],
        ["Language model", "0.5B (student), 7B (teacher)", "Trained, all weights",
         "Frozen; LoRA adapters (rank 64, α = 128) on all linear layers are trained"],
        ["Trainable parameters", "", "634M of 0.94B", "LoRA adapters only"],
    ], [0.22, 0.22, 0.24, 0.32])
    b("<b>Why full fine-tuning for the student:</b> it is small enough (training peaks at 15–18 GiB of GPU memory) "
      "and full fine-tuning gives it the most in-domain skill. A LoRA student learned less (38.1 vs 42.8 open F1, F06).",
      "<b>Why the vision encoder stays frozen:</b> it is already a strong, pre-trained image model. Training it as well "
      "looked better on the validation split but gave no gain on the test set (F01).",
      "<b>Why LoRA for the teacher:</b> full fine-tuning of 8.3B parameters (weights, gradients and optimiser state) "
      "does not fit in one 40 GB slice; LoRA does. It also kept the teacher’s general knowledge: 79.8% on AgMMU vs "
      "79.6% before training (F04).")
    h3("8.5 Optimisation settings")
    t([
        ["", "Student (full fine-tuning)", "Teacher (LoRA)"],
        ["Optimiser", "AdamW, learning rate 2×10⁻⁵", "AdamW, learning rate 1×10⁻⁴"],
        ["Schedule", "Cosine decay with 3% warm-up", "Same"],
        ["Batch", "8 per step × 2 accumulation steps = effective batch 16", "Effective batch 16"],
        ["Epochs", "2 (a full pass over the data, twice)", "2"],
        ["Precision", "FP32 master weights, BF16 computation", "BF16"],
        ["Training data", "VQA-Bench training split (1,839 turns) + instruction set (29,273 turns), shuffled together",
         "Same"],
        ["Repeats", "3 seeds for headline results", "1 run"],
        ["Time on one slice", "1.3–3.6 hours per run", "6.1 hours"],
    ], [0.2, 0.48, 0.32])
    p("The model at the end of training is used; there is no early stopping and no checkpoint selection on the test "
      "set. In total the training runs of the paper took about 68 GPU-slice hours.")
    h3("8.6 Variants built on this procedure")
    b("<b>Distillation on top of fine-tuning</b> — cross-entropy plus a divergence to the teacher (offline, E4) or "
      "also on the student’s own answers (on-policy, E4c).",
      "<b>LoRA instead of full fine-tuning for the student</b> (F06) and <b>training the vision encoder too</b> (F01).",
      "<b>Less training data</b> — 80% of the categories (E4b), 10% of the photos (E7), and VQA-only or "
      "instruction-only data (F08).",
      "<b>After fine-tuning</b> — WiSE-FT weight mixing to undo forgetting (F05/F06) and 4-bit or int8 quantization "
      "for deployment (E6, F03).")


def add_f08(h, h3, p, b, t, box):
    h("F08. Where does the gain come from? (training-data ablation, December 2026)")
    p("<b>Aim:</b> the student beats Farm-LightSeek by about 13 open F1 with the same language model. Is that because "
      "of the stronger backbone or because of the training data? A reviewer is likely to ask. <b>Done:</b> the student "
      "was retrained with the same recipe on parts of the data, 3 seeds each: (a) the VQA training split only, "
      "(b) the instruction data only, which is closest to how Farm-LightSeek was trained. The VQA split is 17 times "
      "smaller, so for (a) the number of epochs was chosen on the validation split from 2, 5 and 10 (5 won); 2 epochs "
      "was also run. The job ran on a 1g.24gb slice (about 13 hours) because all large slices were busy.")
    t([
        ["Training data (InternVL3-1B, SFT)", "Seeds", "Closed %", "Open F1", "p vs full (closed / open)"],
        ["Farm-LightSeek (reported)", "–", "85.9", "28.7", ""],
        ["Agri-LLaVA-7B (reported)", "–", "89.3", "30.8", ""],
        ["Full data: VQA train + instruction (paper)", "3", "87.7 ± 1.5", "41.8 ± 1.0", ""],
        ["VQA train only, 5 epochs (chosen on validation)", "3", "88.3 ± 0.8", "43.1 ± 1.2", "0.55 / 0.46"],
        ["VQA train only, 2 epochs", "3", "87.7 ± 2.0", "34.5 ± 1.4", "1.00 / &lt; 0.001"],
        ["Instruction data only, 2 epochs", "3", "69.6 ± 1.6", "5.4 ± 0.6", "&lt; 0.001 / &lt; 0.001"],
    ], [0.42, 0.08, 0.15, 0.15, 0.2])
    p("<b>Result:</b> the 1,839 VQA training questions alone, trained for 5 epochs, give the same result as the full "
      "31,000 turns (88.3% / 43.1 vs 87.7% / 41.8, not significant). With only 2 epochs the small split is "
      "under-trained (34.5 F1). The instruction-only student scores very low, but for a reason that has nothing to do "
      "with knowledge: it learned to answer in full sentences (median 14 words) and ignores the “single word or "
      "phrase” instruction, so word-overlap F1 and yes/no matching fail. That row measures answer format, not what "
      "the model knows.")
    p("<b>Meaning:</b> the large instruction set adds nothing on VQA-Bench. The gain over Farm-LightSeek comes from "
      "the modern backbone (InternVL3) together with a small amount of in-domain training data in the right answer "
      "format. This answers the open question in the paper (“we did not isolate these factors”); the paper has not "
      "been edited yet.")
