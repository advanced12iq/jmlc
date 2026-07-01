"""Ablation-based module selector for E2.2 experiments.

This is NOT wired into the default graph (round-robin is the default).
Use it explicitly from experiment runners when comparing selection strategies.

Compute cost: N evaluations per selection (one per module).
"""

from __future__ import annotations

import math

from autoresearch.evaluator.base import Evaluator
from autoresearch.state.serializer import serialize
from autoresearch.state.solution import Solution

_TRIVIAL_STUB = "    pass  # ablation stub\n"


def _make_trivial_stub(module_code: str) -> str:
    """Replace all top-level function/class bodies with a stub.

    The stub preserves function signatures so other modules can still import
    them, but the implementation is replaced with `pass`.
    """
    import re
    # Replace def/class bodies: find the first indented block and stub it.
    stubbed = re.sub(
        r"((?:def|class)\s+\w[^\n]*:\n)(?:[ \t]+[^\n]*\n)+",
        r"\1" + _TRIVIAL_STUB,
        module_code,
    )
    return stubbed if stubbed.strip() else _TRIVIAL_STUB


def select_module_by_ablation(
    solution: Solution,
    baseline_score: float,
    evaluator: Evaluator,
    task_spec_direction: str = "maximize",
    eval_mode: str = "fast",
) -> str:
    """Select the module whose removal hurts the score the most.

    For each module, replace it with a trivial stub, evaluate, and measure
    the score drop. Returns the name of the module with the largest drop
    (i.e., the most important module to improve next).

    Falls back to the first module if all ablations fail.

    Args:
        solution: Current best Solution.
        baseline_score: Score of the unmodified solution.
        evaluator: Evaluator to score ablated solutions.
        task_spec_direction: "maximize" or "minimize".
        eval_mode: "fast" or "full" (fast recommended to save budget).

    Returns:
        Module name to improve next.
    """
    if not solution.modules:
        raise ValueError("solution has no modules; cannot ablate")

    module_names = list(solution.modules.keys())
    if len(module_names) == 1:
        return module_names[0]

    drops: dict[str, float] = {}

    for name in module_names:
        stubbed_modules = dict(solution.modules)
        stubbed_modules[name] = _make_trivial_stub(solution.modules[name])
        ablated = Solution(
            modules=stubbed_modules,
            glue_code=solution.glue_code,
            parent_id=solution.solution_id,
        )
        ablated_code = serialize(ablated)
        result = evaluator.evaluate(ablated_code, mode=eval_mode)
        if not result.ok:
            # Failed evaluation = maximum drop (this module is critical).
            drops[name] = math.inf
        else:
            if task_spec_direction == "maximize":
                drops[name] = baseline_score - result.score
            else:
                drops[name] = result.score - baseline_score

    # Return the module whose removal caused the largest drop.
    return max(drops, key=lambda n: drops[n])
