from __future__ import annotations

from typing import Any, Literal, TypedDict

from autoresearch.evaluator.base import EvalResult
from autoresearch.state.solution import Solution
from autoresearch.state.tree import SolutionTree
from schemas.shared import Budget, BudgetUsage, Candidate, OperatorResult, TaskSpec, Trace


class AutoresearchState(TypedDict, total=False):
    baseline_code: str
    dataset_path: str
    task_description: str
    task_spec: TaskSpec | None
    best: Candidate | None
    best_score: float | None
    best_score_ci: tuple[float, float] | None
    best_eval: EvalResult | None
    current_candidate: Candidate | None
    current_eval: EvalResult | None
    last_evaluation: EvalResult | None
    parent_score_at_improve: float | None
    last_working_candidate: Candidate | None
    debug_streak: int
    iteration_count: int
    last_operator: str | None
    last_operator_result: OperatorResult | None
    traces: list[Trace]
    budget: Budget
    budget_used: BudgetUsage
    run_id: str
    config_snapshot: dict[str, Any]
    # Phase 2: modular decomposition
    best_solution: Solution | None
    current_solution: Solution | None
    selected_module_name: str | None
    module_selector_index: int
    # Phase 3: search policy / tree
    tree: SolutionTree
    frontier_node_id: str | None          # selected by node_selector for current iteration
    selected_parent_candidate: Candidate | None   # operator reads this as parent
    selected_parent_solution: Solution | None     # modular parent for improve
    selected_parent_score: float | None           # parent score for delta computation
    next_action: str | None                       # set by operator_selector for edge routing
    n_fast_evals: int
    n_full_evals: int
    last_eval_mode: Literal["fast", "full"] | None
    last_fast_score: float | None
    # Phase 4: knowledge context hits for the current iteration's operator
    last_knowledge_hits: int
    # Calibrate operator: flag set after a successful ensemble to trigger calibrate next
    calibrate_pending: bool
    # Phase 5: LLM selector hint for which operator to run next
    selector_operator_hint: str | None
