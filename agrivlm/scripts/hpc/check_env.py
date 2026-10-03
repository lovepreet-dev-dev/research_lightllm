"""Run INSIDE a PBS job. Reports the GPU allocation and refuses to continue unless
exactly one GPU instance is visible (NITJ HPC policy: one GPU instance per user).

The July 2026 MIG-violation reports showed ~132–256 MiB held on every MIG slice:
that is PyTorch creating a CUDA context on each GPU it can see, which happens when
code runs on the login node (all GPUs visible) instead of inside a job.
"""
import os
import sys


def main() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    print(f"CUDA_VISIBLE_DEVICES={visible!r}")
    print(f"PBS_JOBID={os.environ.get('PBS_JOBID')!r}  host={os.uname().nodename}")
    if os.environ.get("PBS_JOBID") is None:
        print("ERROR: not inside a PBS job — do not run GPU code on the login node.")
        return 2
    try:
        import torch
    except ImportError:
        print("torch not installed in this environment")
        return 3
    n = torch.cuda.device_count()
    print(f"torch {torch.__version__}, visible CUDA devices: {n}")
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"  [{i}] {p.name}  {p.total_memory / 2**30:.1f} GiB")
    if n != 1:
        print(f"ERROR: expected exactly 1 GPU instance, found {n}. Stopping.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
