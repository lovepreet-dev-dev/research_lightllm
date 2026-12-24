import pytest

import controls
import fixed
import validate


def test_support_has_no_query_input():
    assert fixed.support({"a", "b", "c"}, {"a": ["a2", "a1"], "c": ["c1"], "d": ["d1"]}) == {"a": "a1", "c": "c1"}


@pytest.mark.parametrize("delta", [5.01, -5.01, float("nan")])
def test_gate_blocks_drift(delta):
    with pytest.raises(ValueError):
        controls.gate({"novel": dict(n=98, delta=-5), "seen": dict(n=78, delta=delta)})


def test_gate_inclusive():
    controls.gate({"novel": dict(n=98, delta=5), "seen": dict(n=78, delta=-5)})


def test_complete_disallows_missing_or_nonfinite():
    for x in ({"missing": "seed 2"}, [float("nan")]):
        with pytest.raises(ValueError):
            validate.complete({"results": x})


def test_inventory():
    paths = [path for group in validate.PARTS for path in validate.expected(group)]
    assert len(set(paths)) == len(paths) == 15 * (18 + 16 + 16) + 4
    assert all(path.suffix == ".jsonl" and "smoke" not in str(path) for path in paths)
    assert len(list(validate.expected("matched0", True))) == 18
    assert len(list(validate.expected("readout", True))) == 2


def test_incomplete_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(validate, "AGRI", tmp_path)
    with pytest.raises(FileNotFoundError):
        validate.validate(next(validate.expected("matched0", True)), True)
