"""ReAct loop driver.

`generate_baseline(...)` builds an LLM, wires the three tools, runs LangGraph's
`create_react_agent`, and returns the final baseline source code (also written
to disk by the `write_final_baseline` tool).
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import create_react_agent

from autoresearch.config import AutoresearchConfig
from autoresearch.llm.client import build_llm
from baseline_agent.prompts import SYSTEM_PROMPT
from baseline_agent.tools import WRITE_FINAL_SENTINEL, build_tools


def generate_baseline(
    *,
    config: AutoresearchConfig,
    dataset_path: str,
    task_description: str,
    output_dir: Path,
) -> str:
    """Drive the ReAct agent and return the final baseline source code.

    Side effect: writes the final code to `output_dir/baseline.py`.
    Raises RuntimeError if the agent finishes without committing a baseline.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "baseline.py"

    # Use POSIX-style forward slashes so the literal can be embedded in a
    # regular Python string without any backslash escaping headaches.
    dataset_path_abs = Path(dataset_path).resolve().as_posix()

    tools, state = build_tools(
        dataset_path=Path(dataset_path_abs),
        output_path=output_path,
        k_folds=config.k_folds,
        timeout_seconds=config.eval_timeout_seconds,
        eval_mode=config.evaluator_mode,
    )

    llm = build_llm(config)

    system_prompt = SYSTEM_PROMPT.format(
        task_description=task_description.strip(),
        dataset_path=dataset_path_abs,
        max_evaluate_attempts=config.baseline_agent.max_evaluate_attempts,
    )

    agent = create_react_agent(llm, tools=tools)

    initial_messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=(
                "Start by calling `inspect_dataset()` to understand the schema, then "
                "write and verify a simple working baseline, then commit it via "
                "`write_final_baseline`."
            )
        ),
    ]

    result = agent.invoke(
        {"messages": initial_messages},
        config={"recursion_limit": config.baseline_agent.recursion_limit},
    )

    # Primary success path: tool stored the code in shared state.
    if state.get("final_code"):
        return state["final_code"]

    # Fallback: scan tool messages for the sentinel (e.g. if state mutation lost).
    for msg in result.get("messages", []):
        if isinstance(msg, ToolMessage) and WRITE_FINAL_SENTINEL in str(msg.content):
            if output_path.exists():
                return output_path.read_text(encoding="utf-8")

    raise RuntimeError(
        "Baseline agent finished without committing a baseline via "
        "`write_final_baseline`. Last message: "
        f"{result.get('messages', [])[-1] if result.get('messages') else '(no messages)'!r}"
    )
