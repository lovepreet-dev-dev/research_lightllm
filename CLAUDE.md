# research_lightllm

M.Tech thesis repo (NIT Jalandhar): lightweight vision-language model for plant disease detection.

- Literature: `papers/` (PDFs), `docs/Small_LLMs_Agriculture_White_Paper.md` (white paper), synopsis `.docx` files.
- Code: `agrivlm/` — **start with `agrivlm/HANDOFF.md`** (what is done, what is unverified, exact run
  commands for a single GPU machine), then `agrivlm/PLAN.md` and `agrivlm/RUNNING.md`.
- Work happens on branch `claude/affectionate-hypatia-iup7mu`.

Rules for this code:
- Run tests from `agrivlm/`: `python -m pytest -q` (CPU, no GPU needed).
- Keep `transformers<5` (InternVL2.5 remote code breaks on 5.x); torch and torchvision must match.
- Use one GPU per run (`CUDA_VISIBLE_DEVICES=0`). `scripts/hpc/check_env.py` is for PBS jobs only.
- Never commit `data/`, `outputs/` checkpoints, teacher caches or `.hf_cache/`.
