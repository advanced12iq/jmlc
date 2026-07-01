"""Parse module marker comments into a Solution.

Marker format:  # == MODULE: <name> ==
"""

from __future__ import annotations

import re

from autoresearch.state.solution import Solution

_MARKER = re.compile(r"^# == MODULE: (.+?) ==$", re.MULTILINE)


def parse(code: str) -> Solution:
    """Parse module markers in code.

    Falls back to whole-file mode (empty modules, entire code as glue_code)
    when no markers are found. Never raises.
    """
    matches = list(_MARKER.finditer(code))
    if not matches:
        return Solution(modules={}, glue_code=code)

    glue_code = code[: matches[0].start()]
    modules: dict[str, str] = {}

    for i, m in enumerate(matches):
        name = m.group(1).strip()
        content_start = m.end()
        # Skip the single newline that follows the marker line.
        if content_start < len(code) and code[content_start] == "\n":
            content_start += 1
        content_end = matches[i + 1].start() if i + 1 < len(matches) else len(code)
        modules[name] = code[content_start:content_end]

    return Solution(modules=modules, glue_code=glue_code)
