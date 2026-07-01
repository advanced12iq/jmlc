"""Lightweight helper: translate English text to Russian via the shared LLM."""
from __future__ import annotations

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable

from autoresearch.llm.prompts import TRANSLATE_EN_RU_PROMPT


def _content_to_text(content) -> str:
    """Convert LangChain message content to a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                parts.append(str(part["text"]))
        return "".join(parts)
    return str(content)


def translate_en_to_ru(text: str, llm: Runnable) -> str:
    """Translate *text* from English to Russian.

    Returns the original *text* unchanged on any error, so callers never crash.
    """
    if not text.strip():
        return text
    try:
        prompt = TRANSLATE_EN_RU_PROMPT.format(text=text)
        response = llm.invoke(prompt)
        if isinstance(response, BaseMessage):
            return _content_to_text(response.content).strip()
        return _content_to_text(response).strip()
    except Exception:
        return text
