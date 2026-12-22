---
name: agrivlm-experiments
description: "User wants conference-paper-level agrivlm experiments run only on NITJ HPC GPU, never on the Mac"
metadata:
  node_type: memory
  type: feedback
  originSessionId: dfd9675c-bfad-463d-aca9-6d86545f4053
  modified: 2026-10-16T06:01:28.877Z
---

Run every experiment (including tests/smoke checks) on the college H100 HPC via PBS — do NOT run code on the Mac (user, 2026-10-16). Goal: results good enough for a conference paper; multi-day GPU jobs are fine.

**Why:** Mac is an 8 GB M1; user wants all compute on the HPC and a publishable result.
**How to apply:** follow agrivlm/PLAN.md "Experiments — paper protocol" (E0–E7). Validate each stage with a short smoke job on HPC (stand-in for the manual's local-validation rule), chain GPU jobs serially (one MIG slice per user), CPU work on cpuq. Generic GPU wrapper: scripts/hpc/run_gpu.pbs with EXP=scripts/exp/*.sh. See [[nitj-hpc-access]].

Status (2026-10-25): paper draft at agrivlm/paper (pushed to private GitHub lovepreet-dev-dev/research_lightllm). Headline: 0.9B student SFT 87.7/41.8 beats Farm-LightSeek (85.9/28.7); offline KD no gain; on-policy KD helps only in held-out (reduced) setting; confidence escalation at 30% ≈ teacher. Follow-ups live in agrivlm/future/<plan>/ (README + run.sh); 01–03 done (all negative/neutral except 1-tile CPU 5.3 s), 04 AgMMU transfer done (1B student forgets after full FT; LoRA teacher does not); 05 WiSE-FT done (α=0.5 restores AgMMU, keeps VQA-Bench), both in paper as of 2026-10-27. User prefers few long PBS jobs (48 h cap) over many chained ones, and wants every result saved to Mac + pushed.

Status (2026-10-30): plans 06 (LoRA student, 3-seed WiSE-FT, deployed system) and 07 (phi-4 judge) done and in the paper; all planned experiments complete. HPC account expired 2026-10-30 (renew via ERP); raw outputs/f06, f07 still on HPC. Repo has AGENTS.md (keep updated). Next: user wants a separate small-model-for-lawyers project.
