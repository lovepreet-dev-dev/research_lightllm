import importlib.util
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pick_mig", _ROOT / "scripts/hpc/pick_mig.py")
pick_mig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pick_mig)
FIX = Path(__file__).parent / "fixtures"


def _slices():
    return pick_mig.parse((FIX / "nvidia_smi_L.txt").read_text(), (FIX / "nvidia_smi.txt").read_text())


def test_parses_all_mig_slices_with_uuids():
    s = _slices()
    assert len(s) == 12 and all(x["uuid"] for x in s)


def test_busy_slices_detected():
    busy = {(x["gpu"], x["dev"]) for x in _slices() if x["busy"]}
    assert (0, 1) in busy and (1, 0) in busy and (3, 0) in busy
    assert (3, 1) not in busy and (4, 1) not in busy


def test_picks_largest_idle_slice():
    s = pick_mig.pick(_slices(), min_gib=35, max_used_mib=1024)
    assert (s["gpu"], s["dev"], s["profile"]) == (3, 1, "3g.40gb")


def test_none_when_nothing_big_enough():
    assert pick_mig.pick(_slices(), min_gib=45, max_used_mib=1024) is None
