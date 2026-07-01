# Task inference pack (E0.5)

10 baseline scripts (anchor + 9 here) covering classification + regression, different metrics, different libraries. Each pair `<name>.py` + `<name>.truth.json` is a ground-truth TaskSpec.

The phase validator compares the LLM-extracted TaskSpec to `<name>.truth.json` using `task_type`, `metric`, and `target_direction` (other fields informational only).

Pass criteria: 100% on the anchor; ≥ 80% overall (≥ 8/10).
