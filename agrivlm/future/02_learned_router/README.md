# Plan 02 — Learned escalation router (CPU only)

**Why.** The cascade currently ranks queries by one hand-made confidence score. What we actually want
to escalate are queries where the *teacher would improve the answer*. A small learned router using
only signals the edge device already has could rank those better and close more of the
student→teacher gap at the same cloud budget.

**Features (edge-only, no teacher call):** type-aware / mean / min token probability, mean and max token
entropy, yes/no log-probabilities and margin, answer length, closed-question flag inferred from the
question's first word, and question-template keywords (name, scientific, cause, symptom, how, prevent, …).

**Target:** `1[teacher score > student score]`. **Model:** L2-regularised logistic regression (numpy,
IRLS). Pre-declared primary router; a ridge regressor on the score gain is reported as a secondary.

**Protocol.** Image-grouped 5-fold cross-fitting on the test predictions (the router for a question
is always trained on other images), repeated over 20 random fold assignments × 3 student seeds.
Compared with the type-aware heuristic at 10/20/30% escalation; paired bootstrap on per-question
system scores averaged over repetitions.

**Run** (from `~/agrivlm` on the HPC): `bash future/02_learned_router/run.sh`
**Output:** `outputs/f02/router.json`, `outputs/f02/tab_router.tex`, `outputs/f02/fig_router.pdf`.
