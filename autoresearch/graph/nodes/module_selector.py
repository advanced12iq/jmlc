"""module_selector node — round-robin selection of which module to improve next."""

from __future__ import annotations

from collections.abc import Callable

from autoresearch.graph.context import RunContext
from autoresearch.graph.state import AutoresearchState


def module_selector_node(ctx: RunContext) -> Callable[[AutoresearchState], dict]:
    """Select the next module for the Improve operator via round-robin.

    When no modules are present (whole-file fallback), sets selected_module_name=None
    so the improve node falls back to whole-file mode.
    """

    def _node(state: AutoresearchState) -> dict:
        best_solution = state.get("best_solution")
        if best_solution is None or not best_solution.modules:
            return {"selected_module_name": None}

        module_names = list(best_solution.modules.keys())
        idx = state.get("module_selector_index") or 0
        selected = module_names[idx % len(module_names)]
        next_idx = (idx + 1) % len(module_names)

        return {
            "selected_module_name": selected,
            "module_selector_index": next_idx,
        }

    return _node
