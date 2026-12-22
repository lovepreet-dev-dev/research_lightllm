---
name: nitj-hpc-access
description: "How to reach and use the NITJ H100 HPC for agrivlm (login, queues, MIG pinning, rules)"
metadata:
  node_type: memory
  type: reference
  originSessionId: dfd9675c-bfad-463d-aca9-6d86545f4053
  modified: 2026-10-16T05:37:33.387Z
---

SSH: `ssh -i ~/.ssh/id_ed25519 it_25201809@10.10.11.201` (key auth set up 2026-10-16; campus network only).
Single PBS node `master`; binaries in /opt/pbs/bin (not on non-interactive PATH). Home = /Data1/it_25201809.
Rules from user's manual `/Users/lovepreet/Desktop/vibe_projects/research/fedcea/GPU_CPU_UserManual(1).pdf`:
workq = GPU only (CPU-only procs auto-killed), one GPU instance/user, must export CUDA_VISIBLE_DEVICES=MIG-uuid;
cpuq = CPU work, ≤16 cores; per-user qsub caps: 48h walltime, 8 cores, 32 GB RAM, 1 GPU per job (longer work → chain idempotent jobs with -W depend); PYTHONNOUSERSITE=1; big files in /Data*; validate locally first; 15-day bookings.
User explicitly asked to follow HPC rules — never run compute on the login node, only rsync/qsub/qstat/nvidia-smi.
Repo has agrivlm/scripts/hpc/*.pbs and pick_mig.py implementing this. Related: [[agrivlm-experiments]]
