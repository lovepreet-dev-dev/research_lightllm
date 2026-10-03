# Small LLMs for Smart Agriculture: What We Have Learned

Oct 3, 2026 · @Lovepreet Sharma

Thesis: *Developing a Lightweight LLM Framework with Cross-Modal Adaptive Monitoring for Plant Disease Detection* — M.Tech (Data Analytics), Dr B R Ambedkar NIT Jalandhar. Supervisor: Dr. Jaspal Kaur Saini.

## Summary

A useful agricultural language model can be made small enough for a farm device, mainly by **knowledge distillation**: a large "teacher" model trains a small "student" model to copy it. Our base paper, Farm-LightSeek, shows this works: its student has about **1 billion parameters**, roughly seven times fewer than its 7B comparison model, and it loses only 3.4 points on closed (yes/no) questions (85.9% vs 89.3%).

This white paper explains, from the ground up, what we have learned in this phase of our research:

- **Why** farms need small models: a normal 7B model needs about 14 GB of memory, while a typical farm device has 4–8 GB.
- **How** small models are made: distillation, LoRA, pruning and quantization, and why each one exists — plus how a model can combine photos, text and sensor readings and adjust how much it trusts each (cross-modal adaptive monitoring).
- **What** our base paper did, and where it is still weak: free-text answers, and no measured speed or memory.
- **What** other recent papers add, summarised in one table.
- **Where** our work goes next.

The main lesson is simple. Making a model small is no longer the hard part. The hard part is keeping its *free-text* answers — symptom descriptions and advice — correct after it is made small, and knowing when the small model should ask a bigger one for help.

## 1. The problem: why farms need small language models

Farmers need fast, correct answers about crop disease, in the field, often without good internet. Today's best AI models can give those answers, but they are too big to run where the farmer is.

### 1.1 What a farmer actually needs

Crop diseases destroy an estimated 10–40% of harvests every year. When a farmer sees a spotted leaf, three questions matter:

1. **What is it?** (the disease name)
2. **Why do you think so?** (the visible symptoms)
3. **What should I do?** (treatment and prevention)

An ordinary image classifier answers only the first question. A language model can answer all three, in plain words.

### 1.2 Why big models do not fit

Models like ChatGPT run on large server farms. Open models of usable quality usually have 7 billion parameters or more and need about 14 GB of memory. A typical farm computer, such as an NVIDIA Jetson board, has 4–8 GB shared by everything on it. Running a model on such a device, close to where the data is collected, is called edge computing. Sending every photo to the cloud is also unreliable: rural internet is slow, costs data, and fails exactly when it is needed.

### 1.3 The goal of our research

Build a **small language model** — around 1 billion parameters — that looks at a leaf photo, answers a farmer's question in words, and runs on a device in the field. Learning *how* such models are made was the main work of this phase, and it is the main subject of this paper.

## 2. Ground-up basics

Five ideas are enough to follow the rest of this paper: parameters, memory, language models, how a language model is given eyes, and how results are measured.

### 2.1 Parameters: what "size" means

A neural network is a very large collection of numbers. Each number is a **parameter** (or weight). Training finds good values for these numbers; using the trained model is called **inference**. When people say "a 7B model", they mean a model with 7 billion parameters.

### 2.2 Memory: why size decides where a model can run

Every parameter must sit in memory while the model runs:

> Memory needed ≈ number of parameters × bytes per parameter

Models are usually stored in 16-bit numbers (2 bytes each). So:

- a **7B** model needs about **14 GB** — it will not load on a farm device;
- a **1B** model needs about **2 GB** — it fits, with room left for the camera and the app;
- the same 1B model stored in **4-bit** numbers needs only about **0.5 GB**.

Roughly, people call models of **1–3B** parameters "small language models" (SLMs), and models **under 1B** "sub-billion". Both bands can run on edge hardware.

**The central bet.** A large model is a generalist: it stores medicine, law, history and plant science together, and that breadth uses up its parameters. A small model cannot hold everything, but if it will only ever be asked about crop disease, all its capacity can go to crop disease. Narrowing the topic buys back what shrinking the model takes away.

### 2.3 Large language models (LLMs)

An **LLM** is a neural network trained to predict the next word in a sentence. After reading billions of sentences, it learns grammar, facts and some reasoning. It writes its answer one small piece of text (a **token**) at a time. At each step it produces a **probability** for every possible next token, and picks from them. This list of probabilities is called its **output distribution** — an idea that becomes important in Section 3.

### 2.4 Vision-language models (VLMs)

An LLM reads text but cannot see. A **vision-language model** gives it eyes. The standard design, from the **LLaVA** paper, has three parts:

1. a **vision encoder** (usually CLIP) turns the photo into numbers that describe it;
2. a small **projector** translates those numbers into the language model's "word space";
3. the **LLM** reads the translated photo together with the question and writes the answer.

LLaVA trains in two stages: first only the projector learns to connect images to words (**alignment**), then the LLM learns to follow questions about images (**instruction tuning**). Our base paper and most small multimodal models follow this same recipe.

### 2.5 How results are measured

The papers below report their results with different measures. Each one answers a different question:

| Measure | What it tells you | How to read it |
| --- | --- | --- |
| Accuracy | Share of answers that are right | Higher is better; used for yes/no questions and disease labels |
| F1 score | How well the words of a free-text answer match the correct answer, balancing missing words against extra ones | 0–100; higher is better; used for free-text answers |
| mAP (mAP50) | For models that draw boxes around lesions: how well the boxes and labels match; a box counts if it covers at least half of the true box | Higher is better; not the same as accuracy |
| AUROC | How well a model separates known diseases from unknown ones | 50% is guessing, 100% is perfect |
| FPS | Images processed per second | Always check on which hardware |
| GFLOPs | Amount of computation per image | Lower is lighter |

These measures cannot be ranked against each other: 99% accuracy, 95% mAP and 94% AUROC describe different tasks.

## 3. How a small LLM is made

Four techniques make a model small or cheap: **knowledge distillation**, **LoRA**, **pruning** and **quantization**. Distillation matters most for us, because it is the only one that builds a new, smaller model that keeps most of a big model's knowledge.

### 3.1 Knowledge distillation: the teacher and the student

**The problem.** Train a small model on its own and it is much weaker than a big one. It simply has less room to learn.

**The idea** (Hinton et al., 2014). Take a big model that already works well — the **teacher**. Train a small model — the **student** — to copy the teacher's answers, not just the correct labels.

**Why copying beats labels.** Imagine a tomato leaf with early blight. The label says only: *early blight = 1, everything else = 0*. So "late blight", which looks almost the same, counts as just as wrong as "healthy". The teacher instead gives a **soft answer**:

- early blight 72%
- late blight 21%
- septoria leaf spot 5%
- bacterial spot 2%
- healthy 0.1%

Those numbers say *which diseases look alike* — real plant-pathology knowledge that the label throws away. This hidden knowledge is sometimes called **dark knowledge**, and it is why a distilled student beats the same small model trained from scratch.

**Temperature.** A confident teacher may say 99.9% for one class, hiding the useful small numbers. Dividing the teacher's raw scores by a **temperature** T (usually 3–5) softens the answer so those small numbers become visible to the student.

**The training goal.** The student learns from two things at once: the true label, and the teacher's softened answer. In symbols, with student probabilities q, teacher probabilities p, and a mixing weight α:

```latex
\mathcal{L} = \alpha \cdot \mathrm{CE}(y, q) + (1-\alpha)\, T^2 \cdot \mathrm{KL}\big(p_T \,\|\, q_T\big)
```

CE is the usual "match the label" loss. KL (Kullback–Leibler divergence) measures how different two probability lists are; it is zero when the student copies the teacher exactly.

*(Diagram in the shared document: "Knowledge distillation · one training step". Markdown export cannot include it.)*

Both models see the same leaf and question. Only the student changes: after each step it moves a little closer to the teacher's soft answer and to the true label.

### 3.2 What the student can copy

- **The final answer** (response-based) — the simplest and most common choice, and our starting point.
- **The inner layers** (feature-based) — the student also copies how the teacher "sees", not only what it concludes.
- **The relations between examples** (relation-based) — if the teacher puts early and late blight close together, the student should too.

If we can read the teacher's numbers, this is **white-box** distillation. If we only see its text, as with ChatGPT, it is **black-box**: the teacher's written answers simply become training data. Some agriculture papers ask a big model to write disease descriptions. That counts as black-box distillation only if the big model writes the training data once and is then removed; in ECDR-VLM and CMDF-VLM it is still needed for every new photo (Section 5.8).

### 3.3 Distilling a model that writes text

A classifier picks from a few classes. A language model chooses from tens of thousands of tokens at every step, and a question often has many good answers. A small student cannot cover them all, so **which way it copies** decides how it fails:

- **Forward KL** (standard, Hinton): "cover everything the teacher might say". A weak student spreads its guesses between the teacher's answers and writes fluent text the teacher would never write — **hallucination**.
- **Reverse KL** (MiniLLM, 2024): "only say what the teacher would say". The student becomes narrower but more truthful.
- **Skew KL** (DistiLLM, 2024): a steadier version that compares the student with a mix of the teacher's and the student's own answers, instead of with the teacher alone. It comes in two forms, one built on forward KL and one on reverse KL. DistiLLM also reuses the student's earlier answers instead of regenerating them, making training up to 4.3× faster.

For a model that gives farmers treatment advice, a confident wrong answer is the worst failure. That is why we test reverse and skew KL, not only the standard forward KL.

### 3.4 Distilling a vision-language model

Three recent papers show how this works when the model also sees images:

- **LLaVA-MoD (2025)** distils in two steps. First the student copies the teacher's answers (**mimic distillation**). Then it learns which of two answers the teacher prefers (**preference distillation**), so it gains the teacher's *judgement*, not just its wording. Its 2B student beat the 7B Qwen-VL-Chat by 8.8% on average.
- **TinyLLaVA (2024)** tested many small designs and found that good data and training recipes matter more than size: its 3.1B model outperformed 7B models.
- **Teacher–student gap.** If the teacher is far bigger than the student, the student cannot follow it. A middle-sized **teacher assistant** can bridge the gap (for us: 7B → 3B → 1B).

### 3.5 LoRA: cheap training, same size

**The problem.** Teaching a 7B model about farming by retraining all 7 billion numbers needs several large GPUs.

**The idea** (Hu et al., 2022). Freeze the big model. Beside each layer, train two thin extra matrices whose product is the small change the model needs. Usually under 1% of the parameters are trained, with quality close to full retraining.

**Important:** LoRA makes *training* cheaper; the finished model is the same size. So LoRA alone does not make a model small — we use it to adapt the **teacher** to agriculture before distillation.

### 3.6 Pruning: cut what is not needed

Pruning removes parts of a network that contribute little, like trimming dead branches. Removing whole channels or layers (**structured pruning**) gives a smaller model that really runs faster on ordinary hardware. Accuracy drops, but distillation can recover most of it (Section 5, YOLOv11-PKD).

### 3.7 Quantization: store numbers with fewer bits

Quantization stores each number with fewer bits — like rounding 3.14159 to 3.14. Going from 16-bit to 4-bit makes a model about **four times smaller**, usually for a loss of one or two accuracy points. Nearly every model deployed on edge devices is quantized.

### 3.8 How the techniques fit together

The techniques are not rivals; each shrinks a different thing. The usual order is:

1. **Adapt** the teacher to the domain (LoRA).
2. **Prune** (optional), because it changes the model's shape.
3. **Distil** into the small student, which also repairs damage from pruning.
4. **Quantize** last, because it only changes how the finished numbers are stored.

### 3.9 Cross-modal adaptive monitoring

**Cross-modal** means the model uses more than one kind of data together: a leaf photo, a text description, and sensor readings such as temperature, humidity and light. **Adaptive** means it decides, for each new case, how much to trust each kind of data.

The simplest tool is a **gate**: a small part of the network that looks at the photo and the text and gives a weight between 0 and 1. On a blurry photo the gate can lean on the text; on a sharp close-up it can lean on the photo (ECDR-VLM, Section 5.8). Sensor readings can also steer the choice: in low light, trust the infrared camera more (multimodal pest fusion, Section 5.14).

Farm-LightSeek names cross-modal adaptive monitoring as one of its three innovations, and its farm loop collects humidity, temperature and pH. But those readings are turned into text and handled by the system around the model; they do not steer how the model itself combines its inputs. That is the gap the second half of our thesis title addresses.

## 4. Our base paper: Farm-LightSeek

Farm-LightSeek (Jiang et al., IEEE Internet of Things Magazine, 2025) is the closest published work to ours: it distils a LLaVA-style model into a \~1B student that runs at the farm edge and talks about crop disease.

### 4.1 What it built

A farm system that works as a loop: **perceive** (cameras and sensors collect data), **decide** (a small model on an edge device diagnoses the problem), **act** (advice goes to the farmer), with the **cloud** retraining the model and sending updates.

The model follows the LLaVA design (Section 2.4): a CLIP vision encoder, a projector, and a language model. To make it small, the authors replaced LLaVA's large language model with **Qwen2.5-0.5B**, an idea borrowed from TinyLLaVA. The whole model is about **1B parameters**.

### 4.2 How it made the model small: three-stage distillation

1. **Distilled pre-training.** Only the projector is trained. The student learns to turn leaf images into the same "meaning" as the teacher does, by matching the teacher's output distributions (KL divergence) and the way the teacher relates image features to each other.
2. **Supervised fine-tuning.** The projector and the small LLM are trained on high-quality agricultural dialogues, so the model learns to follow questions and hold a conversation.
3. **Distilled fine-tuning.** Distillation again, now on the dialogue task, so the student also inherits the teacher's reasoning on harder agricultural questions.

**Data:** about 400,000 image–question–knowledge samples covering 221 disease and pest types from 16 public datasets (such as PlantVillage and IP102), plus 6,000 high-quality dialogue samples built from Chinese agricultural websites such as the CAAS pests-and-diseases database.

### 4.3 What it achieved

It was tested on two agricultural benchmarks, with some categories deliberately left out of training to test unseen cases (VQA benchmark: 24 categories, 3 pests and 21 diseases; chatbot benchmark: 25 of its 30 categories):

- **Closed (yes/no) questions:** 85.9% accuracy, close to the 7B Agri-LLaVA (89.3%), slightly above the 7B Qwen-VL-Chat (84.5%), and well above TinyLLaVA (77.5%).
- **Free-text (open) answers:** F1 of 28.7, versus 30.8 for Agri-LLaVA.
- **Conversation quality** (judged by GPT-4): 51.5, versus 54.4 for Agri-LLaVA and 50.6 for the original 7B LLaVA.

In short: about **seven times smaller**, with a modest loss in quality.

### 4.4 What it leaves open

- **Free-text answers are the weak spot.** Every model in the paper's table scores only about 22–31 F1 on free-text answers. The student's gap to Agri-LLaVA is also larger there in relative terms (about 7%: 28.7 vs 30.8) than on yes/no questions (about 4%: 85.9 vs 89.3). Free text — symptom descriptions and advice — is what farmers act on. The authors name better "open-set" (free-text) performance as future work.
- **Speed and memory are not measured.** The paper targets edge hardware (a Jetson Nano 4 GB is mentioned) but reports no latency, memory or energy figures.
- **The distillation recipe is thin.** It is a short magazine article, so loss settings and the teacher's details are not fully described.
- **The small model never asks for help.** The cloud is used only for retraining, not for answering questions the small model cannot handle.
- **Data imbalance.** The authors note that rare diseases and some regions are under-represented, and their dialogue data focuses on Chinese farming scenarios — a gap that matters for use in India.

These gaps shape the direction of our own work (Section 7).

## 5. Other recent papers

Recent papers (2024–2026) fall into two groups: methods for building small models, and agricultural systems that use them. The table gives each paper's idea, key result and what it taught us. Results come from different datasets and measures (Section 2.5), so they show what each paper achieved, not which is "best".

| Paper | What it does | Key technique | Key result | Lesson for us |
| --- | --- | --- | --- | --- |
| **Methods for small models** |  |  |  |  |
| MiniLLM (ICLR 2024) | Distils text-generating LLMs | Reverse KL instead of forward KL | Students give more precise, better-calibrated answers than with standard distillation | For free-text answers, *how* the student copies matters |
| DistiLLM (ICML 2024) | Makes LLM distillation faster and more stable | Skew KL; reuses earlier student answers | Up to 4.3× faster training | Distillation is affordable on a single GPU |
| TinyLLaVA (arXiv 2024) | Tests many small vision-language designs | Same LLaVA recipe, smaller language models | 3.1B model outperforms 7B models such as LLaVA-1.5 | Data and recipe matter more than size; our base paper follows its design |
| LLaVA-MoD (ICLR 2025) | Distils a large VLM into a small one | Mimic distillation, then preference distillation | 2B student beats the 7B Qwen-VL-Chat by 8.8%, using 0.3% of the training data | Teach the student the teacher's judgement, not only its wording |
| **Agricultural systems** |  |  |  |  |
| LLMI-CDP (Sci. Reports 2025) | Chat model that diagnoses crop diseases and pests and gives advice | VisualGLM-6B adapted with LoRA | 78.8% disease and 86.7% pest accuracy | LoRA makes training cheap, but the model is still 6B — too big for the edge |
| DINOv2 + LoRA + KD (Comput. Electron. Agric. 2025) | Adapts a large vision model to farm images, then shrinks it | Foundation model → LoRA → distillation into MobileNetV3 | 96.98% on leaf disease with the frozen foundation model alone | The full adapt-then-distil pipeline works on agricultural data |
| YOLOv11-PKD (Agriculture 2026) | Compresses a plant-recognition model | Structured pruning, then distillation | Pruning dropped accuracy from 88.3% to 79.5%; distillation restored 87.9% at 5.0 MB | Distillation repairs most of the damage pruning causes |
| ECDR-VLM (Sci. Reports 2026) | Tiny image + text disease classifier | A big VLM describes every leaf photo, including new ones; a 6.66M-parameter model reads photo + description | 99.12% on PlantVillage; the small classifier alone runs at 700 images/s on a desktop GPU | Text helps, but the big model is needed for every photo, and the output is only a label |
| CMDF-VLM (Sensors 2025) | Earlier version of ECDR-VLM | Cross-attention between image and generated text | 99.08% on PlantVillage, but 87.64% on the harder AI Challenger set | Easy lab datasets overstate real-world accuracy |
| AgriMM (Plant Methods 2026) | Disease detector guided by expert text | Links each lesion region to the phrase that describes it | 95.2% mAP, 11.6 points above image-only models | Expert-written descriptions improve accuracy |
| PlantIF (Plant Phenomics 2026) | Image + text disease diagnosis at large scale | Graph-based fusion of image and text features | 96.95% accuracy on 205,007 images with 410,014 texts | Large paired image–text datasets now exist |
| Multimodal pest fusion (Insects 2025) | Detects pests in real fields from cameras plus sensors | Colour + infrared images + temperature, humidity and light; sensor readings decide which camera to trust | 88.0% mAP50 at 25.7 images/s on a Jetson Xavier (48.3 MB) | Sensor readings can steer fusion, and speed can be measured on a real edge device |
| VLCD (Sensors 2024) | Disease classification with very few examples | A VLM writes prompts for CLIP | 58.16% with 1 example per class, 87.31% with 16 | Rare diseases remain hard for any model |
| Visual-guided anomaly detection (Smart Agric. Tech. 2024) | Rejects diseases never seen in training | Prompt tuning guided by visual features | 93.81% AUROC with only 2 examples per class | A model should know when it does not know — the basis for escalating hard cases |

The summaries below give each paper about a third to half a page. Each answers four questions: what problem it solves, how it works, what it found, and why it matters to us.

### 5.1 MiniLLM — copying the right way for text

*Gu, Dong, Wei and Huang, ICLR 2024*

**The problem.** With standard distillation (forward KL), a small text-writing student tries to cover every answer the teacher might give. It cannot, so it writes text the teacher never would.

**How it works.** It uses **reverse KL**: the student is punished for saying what the teacher would *not* say. The student practises on its own answers, which the teacher scores.

**What it found.** For models from 120M to 13B parameters, students gave more precise, better-calibrated answers (their confidence better matches how often they are right) than with standard distillation.

**Why it matters to us.** Farm-LightSeek's student is weakest on free text; the KL direction may be why. Reverse KL is our first fix to test.

### 5.2 DistiLLM — making distillation faster and more stable

*Ko, Kim, Chen and Yun, ICML 2024*

**The problem.** MiniLLM's method is slow, because the student writes new text at every step, and it can be unstable early in training.

**How it works.** **Skew KL** compares the student to a small mix of teacher and student, which keeps training stable. It also reuses the student's earlier answers instead of always writing new ones.

**What it found.** Equal or better students, with **up to 4.3× faster** training than recent methods.

**Why it matters to us.** We train on one shared GPU, so cost matters. Skew KL is one of the four options we compare.

### 5.3 TinyLLaVA — what makes a small vision-language model good

*Zhou et al., arXiv 2024*

**The problem.** Earlier small vision-language models changed many things at once, so nobody knew which choices mattered.

**How it works.** It keeps the LLaVA recipe and changes one part at a time: the vision encoder, the small language model (1.1B to 2.7B), the training data and the training steps.

**What it found.** Data and training recipe matter more than size: **TinyLLaVA-3.1B** beat 7B models such as LLaVA-1.5 and Qwen-VL.

**Why it matters to us.** Small does not mean weak. Farm-LightSeek copied TinyLLaVA's idea of using a small language model.

### 5.4 LLaVA-MoD — distilling a vision-language model in two steps

*Shu et al., ICLR 2025*

**The problem.** A student that only imitates learns to *sound* like the teacher, not to *judge* like it.

**How it works.** The student uses a **Mixture of Experts** (many small sub-networks, only one or two used per token). Distillation has two steps: **mimic distillation** (copy the teacher's answers), then **preference distillation** (learn which of two answers the teacher prefers).

**What it found.** The 2B student **beat the 7B Qwen-VL-Chat by 8.8%**, using 0.3% of the training data, and hallucinated less than its teacher.

**Why it matters to us.** It is the closest method to ours; preference distillation is a candidate for later work. But Mixture of Experts saves computation, not memory, so a normal student may suit farm devices better.

### 5.5 LLMI-CDP — a chat model for crop diseases and pests

*Wang et al., Scientific Reports 2025*

**The problem.** General chat models such as Qwen-VL or MiniGPT-4 often misread crop disease images and give wrong advice, because they were never trained on agriculture.

**How it works.** The authors start from **VisualGLM-6B**, a Chinese vision-language model built on ChatGLM-6B. A **Q-Former** (a small module that picks out the image features the language model needs) connects the image to the language model. Instead of retraining all 6 billion parameters, they adapt the model with **LoRA**. The model answers in two parts: what the disease or pest is, and how to prevent or treat it.

**What it found.** On a dataset of 2,498 images covering 141 categories (15 crops, 32 pests), it reached **78.8%** accuracy on diseases and **86.7%** on pests, with an overall score of 89.1 — better than five other multimodal chat models.

**Why it matters to us.** It shows that a language model can give useful farming advice, not just a label. It also shows LoRA's limit: training was cheap, but the finished model is still 6B parameters, too large for a farm device. Making it small needs distillation.

### 5.6 DINOv2 + LoRA + distillation — the full pipeline on farm images

*Espejo-Garcia, Guldenring, Nalpantidis and Fountas, Computers and Electronics in Agriculture 2025*

**The problem.** Large "foundation" vision models are very good at understanding images, but they are too big for phones and field devices. Can their knowledge be moved into a small model for farm tasks?

**How it works.** Three steps, which match the pipeline in Section 3.8:

1. Start with **DINOv2**, a large vision model trained on huge numbers of unlabelled images.
2. Adapt it to leaf disease and weed images with **LoRA**, training under 1% of its parameters.
3. **Distil** its knowledge into **MobileNetV3**, a small network designed for mobile phones.

**What it found.** DINOv2 already reached **96.98%** on leaf disease when frozen, with only a final classification layer trained ("linear probing"). LoRA improved on that, and distillation successfully moved the knowledge into the small MobileNetV3 student.

**Why it matters to us.** It is proof that "adapt the big model, then distil it into a small one" works on agricultural data. Our plan follows the same order, but with a language model, so that the student can also explain its answer.

### 5.7 YOLOv11-PKD — distillation repairs pruning damage

*Ma et al., Agriculture 2026*

**The problem.** Pruning makes a model smaller and faster, but it also lowers accuracy. How much of that loss can be won back?

**How it works.** A strong teacher detector (YOLOv11-STC) is trained to recognise 48 desert grassland plants (the DGPlant48 dataset). It is then **pruned**: channels that barely affect the output are removed (the network already stores a number for each channel that shows how much it matters). Finally, the pruned model is trained as a **student** of the original teacher (distillation).

**What it found.** The teacher scored **88.3%** mAP50. Pruning cut parameters by 19.75% and computation by 20%, but dropped accuracy to **79.5%**. Distillation brought it back to **87.9%** at a size of only 5.0 MB — recovering 8.4 of the 8.8 points lost.

**Why it matters to us.** This is the clearest measured example of how the techniques work together: prune to shrink, then distil to repair. It is the strongest argument for distillation in our methodology.

### 5.8 ECDR-VLM — a big model describes, a small model decides

*Liu, Wang, Wu and Wu, Scientific Reports 2026*

**The problem.** Image-only disease classifiers ignore useful knowledge that can be written down in words, such as "brown spots with yellow edges".

**How it works.** A large vision-language model from Zhipu.ai writes three descriptions of each leaf photo — for the training photos and again for every new photo the system checks: the overall look, the lesions, and the colour and texture. A light image network (ShuffleNet-v2) reads the photo. A **cross-attention** layer lets the image and text features find each other, and a **gate** decides how much to trust each one. Only **6.66 million** parameters are trained.

**What it found.** **99.12%** accuracy on PlantVillage and 99.04% on a soybean disease dataset. The small classifier runs at 700 images per second on a desktop GPU (RTX 4090), with 90% less computation and 42% less memory than its earlier version, CMDF-VLM. These figures leave out the big model, which the paper says still describes every photo at use time and "introduces additional latency".

**Why it matters to us.** Text clearly helps, but this is not distillation: the big model is never removed, so the small classifier cannot run alone on a farm device. Its output is also only a label, not an explanation. The lesson for us: always check what a speed figure includes.

### 5.9 CMDF-VLM — the first version, and a warning about datasets

*Liu, Wu, Wang and Ren, Sensors 2025*

**The problem.** The same as ECDR-VLM (5.8), which is its later, faster version: image-only models miss what text can add.

**How it works.** GLM-4V-Plus, a large model from Zhipu.ai, writes three descriptions of each leaf. Every image, including the test images, comes with such a description, so the big model is needed at use time too, as in ECDR-VLM. A frozen BLIP-2 text encoder turns these descriptions into numbers. Several stacked **cross-attention** layers then mix image and text features over several rounds. Because the big models stay frozen, only **1.14 million** parameters are trained — the full system, counting the frozen models, is far larger.

**What it found.** **99.08%** on PlantVillage and 98.74% on a soybean disease dataset — but only **87.64%** on AI Challenger 2018, a harder dataset with 59 classes and more varied photos.

**Why it matters to us.** The same model loses about 11 points when the photos get harder. PlantVillage pictures are clean leaves on plain backgrounds, unlike real fields. A near-99% score on PlantVillage alone tells us little about field performance, so we must test on harder and unseen cases.

### 5.10 AgriMM — expert text that points at the lesion

*Wang and Liu, Plant Methods 2026*

**The problem.** Many diseases look alike, and field photos have busy backgrounds. The model needs help knowing *which part* of the image matters.

**How it works.** AgriMM is a detector: it finds the lesions and draws boxes around them. It uses three new parts: a backbone that sees both small lesions and the whole leaf; a feature pyramid that mixes text into the image features at several scales; and **region–text contrastive learning**, which pulls each lesion region and the phrase that describes it closer together. The text comes from experts, not from a machine.

**What it found.** On a new dataset of 30,000 images of five crops (tomato, cucumber, pepper, eggplant and squash), AgriMM reached **95.2% mAP**, which is **11.6 points better** than image-only models, at 48.7 images per second.

**Why it matters to us.** It is the clearest evidence that good text helps a model see better. For us, it supports using a language model rather than an image classifier, and checking the quality of any text we train on.

### 5.11 PlantIF — image and text at large scale

*Wu et al., Plant Phenomics 2026*

**The problem.** Forcing image and text features into one shared space can erase what is unique to each one.

**How it works.** Image and text features are mapped into two kinds of space: a **shared** space for what both agree on, and **separate** spaces for what only one of them knows. A **graph network** then joins them, treating features as connected points so that related symptoms can share information.

**What it found.** On the largest dataset in our reading — **205,007 images with 410,014 text descriptions** — it reached **96.95%** accuracy, 97.55% precision and 96.84% recall, 1.49 points above the previous best.

**Why it matters to us.** Large paired image–text datasets for plant disease now exist, which is the kind of data a teacher–student pipeline needs. Model size and speed were not its focus.

### 5.12 VLCD — learning a disease from very few photos

*Zhou, Yan, Ding, Cai and Zhang, Sensors 2024*

**The problem.** For a new or rare disease, only a handful of labelled photos exist, so normal training is not possible.

**How it works.** First, pick a few typical photos per disease by clustering. Second, ask **Qwen-VL**, a vision-language model, to describe each one in detail. Third, use these descriptions as prompts for **CLIP**, a model that matches photos to text, to build the classifier. It has two versions: **VLCD** (no training) and **VLCD-T** (light training).

**What it found.** On 57,495 images of 54 diseases, accuracy with one photo per disease was 49.31% (VLCD) and **58.16%** (VLCD-T). With 16 photos per disease it rose to 77.44% and **87.31%**.

**Why it matters to us.** Even with the help of a big model, rare diseases stay hard. A small model will often meet cases it cannot handle, so it needs a way to recognise them and ask for help.

### 5.13 Visual-guided anomaly detection — knowing when you don't know

*Dong, Yao, Fuentes, Jeong, Yoon and Park, Smart Agricultural Technology 2024*

**The problem.** A normal classifier always picks one of the diseases it knows. Shown a disease it has never seen, it gives a confident wrong answer — a real danger for farmers.

**How it works.** The authors use CLIP with **prompt tuning** (learning a small piece of text that guides the model) to tell known from unknown diseases. They found that text concepts alone work poorly on fine-grained plant diseases, so they guide the model with **visual** information, and also reuse the original model's general knowledge.

**What it found.** Using all training data, AUROC was **99.85%** (100% means known and unknown are perfectly separated). With only **2 photos per class** it still reached **93.81%**, better than an older method (CoCoOp) trained on the whole dataset (88.61%).

**Why it matters to us.** It shows a model can learn to say "I don't know". This is the idea behind our escalation design: the small model answers what it is sure about, and sends unfamiliar cases to the bigger teacher in the cloud.

### 5.14 Multimodal pest fusion — cameras plus sensors in the field

*Liu, Li, Yang, Jiang, Wang, Chen, Jiang and Dong, Insects 2025*

**The problem.** A normal camera alone struggles in the field: light changes through the day, backgrounds are busy, and pests are small.

**How it works.** The model combines three kinds of data: ordinary colour photos, **infrared** photos, and **sensor readings** (temperature, humidity and light). An **environment-guided attention** step uses the sensor readings to decide which camera to trust more — for example, the infrared camera in low light. The finished model is 48.3 MB.

**What it found.** On field data collected in Bayannur (Inner Mongolia) and Weifang (Shandong), China, from May to October 2023 — 3,249 colour images, 1,210 infrared images, 720,000 temperature-and-humidity readings and 720,000 light readings — it reached **91.5%** precision, 89.2% recall and **88.0% mAP50**, running at **25.7 images per second on an NVIDIA Jetson Xavier**.

**Why it matters to us.** It is the only paper in our reading where sensor readings steer how the model combines its inputs, and the only one that measures speed on a real edge device. That is the "adaptive monitoring" half of our thesis title. It has no language model, so it cannot explain or advise; adding that is our part.

## 6. What we have learned

Nine lessons sum up this phase. Each one comes from the papers above and shapes a decision in our own work.

1. **A useful small model is possible.** A \~1B student can come within a few points of a 7B model on closed (yes/no) questions (Farm-LightSeek: 85.9% vs 89.3%). A well-trained small model can even beat bigger models (TinyLLaVA, LLaVA-MoD).
2. **Distillation is the main tool; the others support it.** LoRA makes training cheap but does not shrink the model. Pruning shrinks it but hurts accuracy, and distillation repairs most of that (YOLOv11-PKD: 79.5% back to 87.9%). Quantization is the cheap last step.
3. **Free-text answers are where small models are weakest.** All models score low on free text (about 22–31 F1 in the base paper), and the student's relative gap is larger there (about 7%) than on yes/no questions (about 4%). This is exactly the part farmers rely on: symptom descriptions and advice.
4. **How the student copies matters for text.** Standard forward KL can make a small student hallucinate. Reverse KL (MiniLLM), skew KL (DistiLLM) and preference distillation (LLaVA-MoD) are the known fixes. None of the agricultural papers we reviewed use them.
5. **The teacher must fit the student.** An open-weight teacher lets the student copy its full probability lists, not just its text. Teacher and student should share the same vocabulary, so that their token-level answers can be compared one-to-one. A teacher much bigger than the student may need a middle-sized assistant.
6. **Language makes vision better.** Text written by experts or by a big VLM raises image accuracy (AgriMM: +11.6 points). A big model can write this text. But if it must also describe every new photo, as in ECDR-VLM and CMDF-VLM, it has not been removed — that is not distillation.
7. **Easy datasets flatter models.** Near-99% scores on PlantVillage drop to about 88% on more varied data (CMDF-VLM). Results must be checked on harder, unseen cases.
8. **A small model must know its limits.** Rare and unseen diseases are hard (VLCD: 58% with one example). Models that can say "I don't know" (visual-guided anomaly detection: 93.81% AUROC) point to a simple design: answer easy cases on the device and send hard ones to a bigger model.
9. **Monitoring should adapt to the field.** A gate can decide, photo by photo, how much to trust the image and the text (ECDR-VLM), and sensor readings can steer that choice (multimodal pest fusion, which runs at 25.7 images per second on a Jetson Xavier). Farm-LightSeek collects sensor data but keeps it outside the model.

## 7. Conclusion and future work

Small language models for agriculture are now practical: knowledge distillation can shrink a 7B vision-language model to about 1B parameters while keeping most of its accuracy on closed (yes/no) questions. What is still missing is a small model whose *free-text* answers stay reliable, that knows when to ask for help, whose speed and memory have actually been measured on an edge-class device, and that adapts how it combines photos, text and sensor readings to field conditions. Our work builds directly on Farm-LightSeek to close these four gaps:

1. **Free-text-aware distillation.** Distil a 7B teacher (Qwen2.5-VL-7B, first adapted to agriculture with LoRA) into a \~1B student (InternVL2.5-1B, whose language model is the same Qwen2.5-0.5B used by Farm-LightSeek). Compare the ways the student can copy — labels only, forward KL, reverse KL and two skew KL variants — and give extra weight to rare diseases. Success means better free-text answers without losing yes/no accuracy. (Farm-LightSeek calls free-text questions "open-set"; that is different from the unseen diseases in Section 5.13.)
2. **Confidence-aware escalation from device to cloud.** The student answers on the device. When it is unsure, or the disease looks unfamiliar, the question goes to the cloud teacher. The test: escalating by confidence must beat escalating at random, at every escalation rate, and come as close as possible to the best possible (oracle) choice. Unfamiliar diseases are tested with the base paper's 24 held-out categories.
3. **Measured deployment.** Quantize the student and report accuracy, free-text quality, escalation rate, latency and memory together on an 8 GB edge-class device (our M1 laptop as a stand-in; a Jetson if one becomes available), so that "lightweight" is shown with numbers rather than claimed.
4. **Adaptive cross-modal monitoring.** Let the model decide, for each photo, how much to trust the image and the text (as ECDR-VLM's gate does), and extend that choice to field conditions such as image quality and sensor readings (temperature, humidity, light), following the multimodal pest-fusion study (Section 5.14).

All results will use the same benchmark (Agri-LLaVA VQA-Bench) and the same scoring code as Farm-LightSeek, so they can be compared directly with its 85.9% and 28.7.

**Practical limits.** The college HPC gives one GPU slice per user. The 7B teacher and the 1B student do not fit on it together, so the teacher's answers are computed once and saved, and the student is then trained from the saved answers (offline distillation). The 59 GB image-alignment dataset is skipped, because the student model already understands images.

Later work can extend this with preference distillation (as in LLaVA-MoD), a teacher assistant between the 7B teacher and 1B student, and testing on more varied field images.

## References

### Base paper

1. D. Jiang, Z. Shen, Q. Zheng, T. Zhang, W. Xiang, J. Jin, "Farm-LightSeek: An Edge-Centric Multimodal Agricultural IoT Data Analytics Framework With Lightweight LLMs," *IEEE Internet of Things Magazine*, vol. 8, no. 5, pp. 72–79, 2025. [doi:10.1109/MIOT.2025.3575887](https://doi.org/10.1109/MIOT.2025.3575887) · [arXiv:2506.03168](https://arxiv.org/abs/2506.03168)

### Foundations and methods for small models

2. G. Hinton, O. Vinyals, J. Dean, "Distilling the Knowledge in a Neural Network," NIPS Deep Learning Workshop, 2014. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
3. E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," ICLR, 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
4. H. Liu, C. Li, Q. Wu, Y. J. Lee, "Visual Instruction Tuning (LLaVA)," NeurIPS, 2023. [arXiv:2304.08485](https://arxiv.org/abs/2304.08485)
5. Y. Gu, L. Dong, F. Wei, M. Huang, "MiniLLM: Knowledge Distillation of Large Language Models," ICLR, 2024. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)
6. J. Ko, S. Kim, T. Chen, S.-Y. Yun, "DistiLLM: Towards Streamlined Distillation for Large Language Models," ICML, 2024. [arXiv:2402.03898](https://arxiv.org/abs/2402.03898)
7. B. Zhou et al., "TinyLLaVA: A Framework of Small-scale Large Multimodal Models," arXiv, 2024. [arXiv:2402.14289](https://arxiv.org/abs/2402.14289)
8. F. Shu et al., "LLaVA-MoD: Making LLaVA Tiny via MoE Knowledge Distillation," ICLR, 2025. [arXiv:2408.15881](https://arxiv.org/abs/2408.15881)

### Agricultural papers

9. Y. Wang et al., "A large language model for multimodal identification of crop diseases and pests (LLMI-CDP)," *Scientific Reports*, vol. 15, Art. 21959, 2025. [doi:10.1038/s41598-025-01908-0](https://doi.org/10.1038/s41598-025-01908-0)
10. B. Espejo-Garcia, R. Guldenring, L. Nalpantidis, S. Fountas, "Foundation vision models in agriculture: DINOv2, LoRA and knowledge distillation for disease and weed identification," *Computers and Electronics in Agriculture*, vol. 239, Art. 110900, 2025. [doi:10.1016/j.compag.2025.110900](https://doi.org/10.1016/j.compag.2025.110900)
11. H. Ma et al., "Research into and Application of Lightweight Models Based on Model Pruning and Knowledge Distillation in Desert Grassland Plant Recognition (YOLOv11-PKD)," *Agriculture*, vol. 16, no. 5, Art. 526, 2026. [doi:10.3390/agriculture16050526](https://doi.org/10.3390/agriculture16050526)
12. W. Liu, H. Wang, G. Wu, Y. Wu, "Enhancing crop disease recognition framework via vision-language model with cross-attention and gated fusion (ECDR-VLM)," *Scientific Reports*, vol. 16, Art. 22380, 2026. [doi:10.1038/s41598-026-53376-9](https://doi.org/10.1038/s41598-026-53376-9)
13. W. Liu, G. Wu, H. Wang, F. Ren, "Cross-Modal Data Fusion via Vision-Language Model for Crop Disease Recognition (CMDF-VLM)," *Sensors*, vol. 25, no. 13, Art. 4096, 2025. [doi:10.3390/s25134096](https://doi.org/10.3390/s25134096)
14. X. Wang, J. Liu, "Enhancing plant disease detection through multi-modal integration of visual and textual data (AgriMM)," *Plant Methods*, vol. 22, Art. 30, 2026. [doi:10.1186/s13007-026-01521-w](https://doi.org/10.1186/s13007-026-01521-w)
15. X. Wu et al., "PlantIF: Multimodal semantic interactive fusion via graph learning for plant disease diagnosis," *Plant Phenomics*, vol. 8, Art. 100132, 2026. [doi:10.1016/j.plaphe.2025.100132](https://doi.org/10.1016/j.plaphe.2025.100132)
16. Y. Zhou, H. Yan, K. Ding, T. Cai, Y. Zhang, "Few-Shot Image Classification of Crop Diseases Based on Vision–Language Models (VLCD)," *Sensors*, vol. 24, no. 18, Art. 6109, 2024. [doi:10.3390/s24186109](https://doi.org/10.3390/s24186109)
17. J. Dong, Y. Yao, A. Fuentes, Y. Jeong, S. Yoon, D. S. Park, "Visual information guided multi-modal model for plant disease anomaly detection," *Smart Agricultural Technology*, vol. 9, Art. 100568, 2024. [doi:10.1016/j.atech.2024.100568](https://doi.org/10.1016/j.atech.2024.100568)
18. Z. Liu, S. Li, Y. Yang, X. Jiang, M. Wang, D. Chen, T. Jiang, M. Dong, "High-Precision Pest Management Based on Multimodal Fusion and Attention-Guided Lightweight Networks," *Insects*, vol. 16, no. 8, Art. 850, 2025. [doi:10.3390/insects16080850](https://doi.org/10.3390/insects16080850)

### Our earlier explanatory guide (in the project repository)

- *Lightweight LLMs and Cross-Modal Adaptive Monitoring: A Ground-Up Guide to the Literature* — `Lightweight_LLM_Guide_FINAL.docx`

Sections 2 and 3 of this paper are a shorter, simpler version of the foundations in this guide, which gives each concept in more depth.
