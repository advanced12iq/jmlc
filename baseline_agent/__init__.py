"""ReAct baseline-generator agent.

Given a dataset path + a free-form task description, drives an LLM through
inspect → propose → evaluate → finalize loop until a working baseline `.py`
file (matching the autoresearch evaluator contract) is produced.

Public entry: `generate_baseline(...)` from `baseline_agent.agent`.
"""

from baseline_agent.agent import generate_baseline

__all__ = ["generate_baseline"]
