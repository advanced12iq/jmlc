"""Assemble a Solution back into a Python code string.

serialize(parse(code)) == code  (modulo trailing whitespace)
"""

from __future__ import annotations

from autoresearch.state.solution import Solution


def serialize(solution: Solution) -> str:
    """Return full Python code for the solution.

    Whole-file mode (empty modules): returns glue_code as-is.
    Modular mode: glue_code + marker + content for each module.
    """
    if not solution.modules:
        return solution.glue_code

    parts: list[str] = [solution.glue_code]
    for name, content in solution.modules.items():
        parts.append(f"# == MODULE: {name} ==\n{content}")
    return "".join(parts)
