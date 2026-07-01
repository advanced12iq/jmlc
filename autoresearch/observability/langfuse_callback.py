"""Langfuse handler factory.

Returns a CallbackHandler scoped to a specific `run_id` so all LLM calls
inside one run cluster under a single root trace.

Supports both Langfuse v2 (`langfuse.callback.CallbackHandler`) and
v3 (`langfuse.langchain.CallbackHandler`).

If `enabled=False`, returns None silently. If credentials are missing or
the constructor fails, returns None **and** writes a one-line diagnostic to
stderr so the failure isn't silent.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from autoresearch.config import AutoresearchConfig


def _import_callback_handler():
    """Return the CallbackHandler class for whichever Langfuse version is installed.
    Raises ImportError with a combined message if neither is available."""
    errors: list[str] = []
    try:
        from langfuse.langchain import CallbackHandler  # type: ignore
        return CallbackHandler
    except Exception as exc:
        errors.append(f"langfuse.langchain: {exc!r}")
    try:
        from langfuse.callback import CallbackHandler  # type: ignore
        return CallbackHandler
    except Exception as exc:
        errors.append(f"langfuse.callback: {exc!r}")
    raise ImportError("; ".join(errors))


def get_langfuse_handler(config: AutoresearchConfig, run_id: str) -> Any | None:
    if not config.langfuse.enabled:
        return None

    pub = os.environ.get("LANGFUSE_PUBLIC_KEY")
    sec = os.environ.get("LANGFUSE_SECRET_KEY")
    if not (pub and sec):
        print(
            "[langfuse] missing creds (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY) — tracing disabled",
            file=sys.stderr,
        )
        return None

    try:
        CallbackHandler = _import_callback_handler()
    except Exception as exc:
        print(f"[langfuse] import failed: {exc}", file=sys.stderr)
        return None

    host = (
        config.langfuse.host
        or os.environ.get("LANGFUSE_HOST")
        or os.environ.get("LANGFUSE_BASE_URL")
        or None
    )
    if host:
        os.environ["LANGFUSE_HOST"] = host  # v3 SDK reads only LANGFUSE_HOST
    tags = list(config.langfuse.tags) + [f"run:{run_id}"]

    # v3 init API differs from v2: it pulls creds from env or from
    # langfuse.Langfuse() singleton. We try the explicit kwargs first
    # (works on v2), and fall back to no-arg construction (v3).
    try:
        try:
            return CallbackHandler(
                public_key=pub,
                secret_key=sec,
                host=host,
                session_id=run_id,
                tags=tags,
            )
        except TypeError:
            # v3 CallbackHandler takes no constructor kwargs; configure the
            # underlying client via env vars (which the user has already set).
            os.environ.setdefault("LANGFUSE_HOST", host or "")
            return CallbackHandler()
    except Exception as exc:
        print(f"[langfuse] handler init failed: {exc!r}", file=sys.stderr)
        return None


def push_iteration_score(
    handler: Any | None,
    *,
    name: str,
    value: float,
    comment: str = "",
    trace_id: str | None = None,
) -> None:
    """Best-effort custom-score push, scoped to a trace_id when available.

    In langfuse v3+ the API requires `trace_id` — without it the server returns
    400. We resolve the trace_id from:
      1. an explicit `trace_id=` argument, or
      2. the langchain CallbackHandler's current trace context (v3 only).
    If we can't determine one, we silently skip (no flood of 400s).
    """
    if handler is None:
        return
    try:
        client = (
            getattr(handler, "langfuse", None)
            or getattr(handler, "client", None)
        )
        if client is None:
            try:
                from langfuse import get_client  # type: ignore

                client = get_client()
            except Exception:
                return

        tid = trace_id or _current_trace_id(handler, client)
        if tid is None:
            # v3 won't accept score without trace_id; skip to avoid Bad Request floods.
            return

        if hasattr(client, "create_score"):
            client.create_score(
                name=name, value=float(value), comment=comment, trace_id=tid
            )
        elif hasattr(client, "score"):
            client.score(
                name=name, value=float(value), comment=comment, trace_id=tid
            )
    except Exception:
        pass


def _current_trace_id(handler: Any, client: Any) -> str | None:
    """Try a few well-known attributes for the active trace id."""
    # v3 langchain handler exposes `.trace_id` after a chain has started.
    tid = getattr(handler, "trace_id", None)
    if tid:
        return str(tid)
    # v3 client OTel-context helper, if available
    for attr in ("get_current_trace_id", "current_trace_id"):
        getter = getattr(client, attr, None)
        if callable(getter):
            try:
                tid = getter()
                if tid:
                    return str(tid)
            except Exception:
                pass
    return None
