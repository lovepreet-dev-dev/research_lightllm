"""Print the UUID of one free MIG slice, for `export CUDA_VISIBLE_DEVICES=...` in a PBS job.

NITJ HPC manual: GPU jobs must pin themselves to one MIG instance found with `nvidia-smi -L`.
This only parses `nvidia-smi` text (stdlib, no CUDA context is opened). A slice counts as free
when no process runs on it and it uses less than --max-used-mib. The largest free slice wins.
Unpartitioned GPUs are never chosen. Exit code 1 if no slice is free.

  python scripts/hpc/pick_mig.py --min-gib 35
"""
import argparse
import re
import subprocess
import sys

_L_GPU = re.compile(r"^GPU (\d+):")
_L_MIG = re.compile(r"^\s+MIG (\S+)\s+Device\s+(\d+): \(UUID: (MIG-[0-9a-f-]+)\)")
# "|  3    2   0   1  |              47MiB / 40448MiB    | ..."
_TABLE_MIG = re.compile(r"^\|\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+\|\s+(\d+)MiB\s*/\s*(\d+)MiB")
# "|    1    1    0          394367      C   python      15130MiB |"
_PROC = re.compile(r"^\|\s+(\d+)\s+(\d+|N/A)\s+(\d+|N/A)\s+\d+\s+\S+\s+")


def parse(list_text: str, smi_text: str) -> list[dict]:
    uuids, gpu = {}, None
    for line in list_text.splitlines():
        if m := _L_GPU.match(line):
            gpu = int(m.group(1))
        elif (m := _L_MIG.match(line)) and gpu is not None:
            uuids[(gpu, int(m.group(2)))] = (m.group(1), m.group(3))

    slices, busy, section = [], set(), None
    for line in smi_text.splitlines():
        if "MIG devices:" in line:
            section = "mig"
        elif "Processes:" in line:
            section = "proc"
        elif section == "mig" and (m := _TABLE_MIG.match(line)):
            g, gi, _ci, dev, used, total = map(int, m.groups())
            profile, uuid = uuids.get((g, dev), ("?", None))
            slices.append(dict(gpu=g, gi=gi, dev=dev, used_mib=used, total_mib=total,
                               profile=profile, uuid=uuid))
        elif section == "proc" and (m := _PROC.match(line)) and m.group(2) != "N/A":
            busy.add((int(m.group(1)), int(m.group(2))))
    for s in slices:
        s["busy"] = (s["gpu"], s["gi"]) in busy
    return slices


def pick(slices: list[dict], min_gib: float, max_used_mib: int) -> dict | None:
    free = [s for s in slices if s["uuid"] and not s["busy"]
            and s["used_mib"] < max_used_mib and s["total_mib"] >= min_gib * 1024]
    return max(free, key=lambda s: (s["total_mib"], -s["used_mib"]), default=None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-gib", type=float, default=0)
    ap.add_argument("--max-used-mib", type=int, default=1024)
    a = ap.parse_args()
    run = lambda *c: subprocess.run(["nvidia-smi", *c], capture_output=True, text=True, check=True).stdout
    slices = parse(run("-L"), run())
    for s in slices:
        print(f"GPU{s['gpu']} dev{s['dev']} {s['profile']:<8} {s['used_mib']:>6}/{s['total_mib']} MiB"
              f" {'BUSY' if s['busy'] else 'idle'}", file=sys.stderr)
    s = pick(slices, a.min_gib, a.max_used_mib)
    if s is None:
        print(f"no free MIG slice with >= {a.min_gib} GiB", file=sys.stderr)
        return 1
    print(s["uuid"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
