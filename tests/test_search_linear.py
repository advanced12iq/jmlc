"""Pure-logic test for linear search routing."""

from autoresearch.search.linear import decide
from schemas.shared import Budget, BudgetUsage


def test_decide_continues_with_budget():
    budget = Budget(max_iterations=5, max_wall_seconds=60.0)
    used = BudgetUsage(iterations=2, wall_seconds=10.0)
    assert decide(budget, used) == "improve"


def test_decide_stops_on_iterations():
    budget = Budget(max_iterations=3, max_wall_seconds=60.0)
    used = BudgetUsage(iterations=3, wall_seconds=10.0)
    assert decide(budget, used) == "done"


def test_decide_stops_on_wallclock():
    budget = Budget(max_iterations=999, max_wall_seconds=10.0)
    used = BudgetUsage(iterations=1, wall_seconds=10.5)
    assert decide(budget, used) == "done"
