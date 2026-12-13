import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "future" / "14_candx"))
from seqft_sets import only_new_exclusions  # noqa: E402


def test_only_new_keeps_heldout_only():
    excl = only_new_exclusions(["a", "b", "c", "d"], ["b", "d"])
    assert excl == ["a", "c"]
    assert not set(excl) & {"b", "d"}


def test_only_new_ignores_unknown_heldout():
    assert only_new_exclusions(["a", "b"], ["z"]) == ["a", "b"]
