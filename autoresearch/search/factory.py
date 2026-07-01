"""Factory for NodeSelector instances."""

from __future__ import annotations

from autoresearch.config import SearchConfig
from autoresearch.search.base import NodeSelector


def make_node_selector(cfg: SearchConfig, *, llm=None) -> NodeSelector:
    if cfg.policy == "linear":
        from autoresearch.search.linear import LinearSelector
        return LinearSelector()
    if cfg.policy == "beam":
        from autoresearch.search.beam import BeamSelector
        return BeamSelector(k=cfg.beam_k)
    if cfg.policy == "tree":
        from autoresearch.search.tree import TreeSelector
        return TreeSelector(c=cfg.ucb_c)
    if cfg.policy == "cost_aware":
        from autoresearch.search.cost_aware import CostAwareSelector
        return CostAwareSelector(c=cfg.ucb_c, lambda_cost=cfg.cost_lambda)
    if cfg.policy == "llm":
        from autoresearch.search.llm import LLMSelector
        if llm is None:
            raise ValueError(
                "LLMSelector requires an LLM instance. Pass llm=ctx.llm to make_node_selector."
            )
        return LLMSelector(
            llm=llm,
            include_code=cfg.llm_selector_include_code,
            max_tree_chars=cfg.llm_selector_max_tree_chars,
        )
    raise ValueError(f"Unknown search policy: {cfg.policy!r}")
