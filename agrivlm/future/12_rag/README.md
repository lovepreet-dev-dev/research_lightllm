# Plan 12 — RAG vs fine-tuning vs distillation, with the same data (paper_v2)

**Question.** Instead of training on the agricultural data, can a model simply *retrieve* from it? And does
retrieval still help a fine-tuned or distilled student? Same training data in every arm: VQA-Bench train
turns (+ optionally the instruction set) become the retrieval database.

**Method (fixed before any result).** Retriever = CLIP ViT-L/14 image embeddings (`retrieve.py`; the
SigLIP text tokenizer needs `sentencepiece`, which the env lacks, so CLIP was used instead of adding a
package). Per test image: rank database images by cosine similarity; per retrieved image keep its training
turn whose question is closest (CLIP text embeddings) to the test question; the top-k turns are written as
a short text block before the question ("Reference cases from the training data with similar images ...";
answers cut to 40 words). Text only — no extra images — so the edge prompt stays cheap. The query image is
never in the database (VQA-Bench train/test share no images).

**Protocol.** Database source (VQA only / VQA + instruction) and k ∈ {1, 3, 5} are chosen on the validation
split (15% of train images, removed from the database for validation queries) with the **zero-shot**
InternVL3-1B (never trained on validation images); that single configuration is then used for every model on
test. Test arms (same checkpoints as the existing no-RAG files, so comparisons are paired): zero-shot 1B,
SFT ×3 seeds, SFT + on-policy KD ×3, + WiSE-FT α=0.5 ×3, Qwen2.5-VL-7B zero-shot, LoRA teacher.
Near-duplicate check: re-run the 1B arms with database images of similarity ≥ 0.95 to the query removed.
Every retrieval file stores the retrieved uids, images and similarities (proof + leakage audit).

**Run:** `qsub` `download.sh` + `smoke_cpu.sh` on cpuq; GPU: `job.sh` via `run_gpu.pbs` (MIN_GIB=35).
**Cost:** ≈ 4–8 GPU-hours. **Outputs:** `outputs/f12/rag/` (retrieval files + stats), `outputs/f12_val/`
(validation grid, `best.json`), `outputs/f12/*_rag*.jsonl`, `outputs/f12/summary.json`, `outputs/f12/tab_rag.tex`.

Note: SFT seeds 1–2 here are the plan-06 retrains (`ckpt/f06/sft_s*`), whose no-RAG predictions are
`outputs/f06/sft_s*.jsonl`; the paper's SFT seeds 1–2 checkpoints were deleted. Pairs are always same-checkpoint.
