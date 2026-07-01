"""Per-run dependency context shared by all graph nodes.

Built once in `graph.build.build_autoresearch_subgraph` and captured by
each node closure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.runnables import Runnable

from autoresearch.config import AutoresearchConfig
from autoresearch.evaluator.base import Evaluator
from autoresearch.observability.artifact_writer import ArtifactWriter


@dataclass
class RunContext:
    config: AutoresearchConfig
    llm: Runnable
    evaluator: Evaluator
    artifact_writer: ArtifactWriter
    langfuse_handler: Any | None
    run_dir: Path
    # Phase 4: optional knowledge store (None when use_knowledge=false)
    knowledge_store: Any | None = None  # KnowledgeStore | None (avoid circular import)
