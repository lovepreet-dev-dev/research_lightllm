# Vendored: Agri-LLaVA VQA evaluation metrics

Source: https://github.com/Kki2Eve/Agri-LLaVA — `agri_llava/eval/eval_metrics/`
Files: `evaluate_metrics.py`, `utils.py`, `glossary.py` (copied **unmodified**).
Licence: Apache License 2.0 (see `LICENSE` in this directory).

Why vendored: the base paper (Farm-LightSeek, IEEE IoT Magazine 2025) reports its
VQA-Bench numbers (closed-set accuracy 85.9, open-set F1 28.7) under this benchmark's
scoring convention. Using the original code unchanged keeps our numbers comparable.

Known quirks deliberately preserved (they are part of the reported protocol):
1. Closed (Yes/No) questions are scored by *substring* match in `run_eval.py`
   (re-implemented in `agrivlm.eval.agri_vqa.score_official`): a prediction counts if
   it contains "yes" or "no" anywhere and also contains the ground truth. "not"
   contains "no", so some wrong answers are credited. `score_strict` fixes this.
2. `glossary.normalize_word` passes `re.UNICODE` as the positional `count` argument
   of `Pattern.sub`, so at most 32 periods are stripped; the `period_strip` pattern's
   look-behind is malformed. Both are inherited from the original VQA evaluation code.
3. `calculate_exactmatch` returns matched-reference-words / candidate-length, not a
   true exact match.
