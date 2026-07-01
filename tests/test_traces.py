"""Round-trip test for trace JSONL persistence."""

from pathlib import Path

from autoresearch.memory.traces import append_trace, read_traces
from schemas.shared import Trace


def test_round_trip(tmp_path: Path):
    path = tmp_path / "t.jsonl"
    t1 = Trace(
        iteration=1,
        parent_hash="a",
        child_hash="b",
        parent_score=0.5,
        child_score=0.6,
        child_score_ci=(0.55, 0.65),
        delta=0.1,
        success=True,
        wall_seconds=1.0,
    )
    t2 = Trace(
        iteration=2,
        parent_hash="b",
        child_hash="c",
        parent_score=0.6,
        child_score=0.55,
        child_score_ci=(0.50, 0.60),
        delta=-0.05,
        success=False,
        wall_seconds=1.2,
    )
    append_trace(path, t1)
    append_trace(path, t2)
    out = read_traces(path)
    assert len(out) == 2
    assert out[0] == t1
    assert out[1] == t2
