"""Single-shot Langfuse probes. Not a pytest test — run directly:

    python tests/probe_langfuse.py

Each probe is isolated; comment in/out as needed for diagnostics.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

# Normalize host env var (v3 reads LANGFUSE_HOST, our .env has LANGFUSE_BASE_URL)
if not os.environ.get("LANGFUSE_HOST") and os.environ.get("LANGFUSE_BASE_URL"):
    os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"]


def probe_a_handler_no_args() -> None:
    """A) CallbackHandler() with no args — pure v3 style."""
    print("\n=== A) CallbackHandler() no-args ===")
    from langfuse.langchain import CallbackHandler

    handler = CallbackHandler()
    print(f"  type: {type(handler).__name__}")
    print(f"  attrs: trace_id={getattr(handler, 'trace_id', '<n/a>')}, "
          f"client={type(getattr(handler, 'client', None)).__name__}")


def probe_b_get_client() -> None:
    """B) langfuse.get_client() — confirm host & auth."""
    print("\n=== B) langfuse.get_client() ===")
    from langfuse import get_client

    client = get_client()
    print(f"  type: {type(client).__name__}")
    print(f"  host: {getattr(client, 'host', '<n/a>')}")
    # The auth_check method confirms creds.
    if hasattr(client, "auth_check"):
        try:
            ok = client.auth_check()
            print(f"  auth_check: {ok}")
        except Exception as exc:
            print(f"  auth_check raised: {exc!r}")


def probe_c_single_llm_call() -> None:
    """C) One LLM call traced via CallbackHandler — should produce ONE clean trace,
    NO Bad Request floods."""
    print("\n=== C) One LLM call through the handler ===")
    from langchain_core.messages import HumanMessage
    from langfuse.langchain import CallbackHandler

    from autoresearch.config import AutoresearchConfig, LangfuseConfig, LLMConfig
    from autoresearch.llm.client import build_llm
    from schemas.shared import Budget

    cfg = AutoresearchConfig(
        llm=LLMConfig(provider="openai", model="openai/gpt-4o-mini", timeout=60),
        budget=Budget(max_iterations=1, max_wall_seconds=60.0),
        langfuse=LangfuseConfig(enabled=True),
    )
    handler = CallbackHandler()
    llm = build_llm(cfg, handler)
    response = llm.invoke([HumanMessage(content="Reply with exactly one word: 'pong'")])
    print(f"  content: {getattr(response, 'content', response)!r}")
    print(f"  handler.trace_id (post-call): {getattr(handler, 'trace_id', '<n/a>')!r}")

    # Force a flush so any Bad Request would surface here.
    try:
        from langfuse import get_client
        get_client().flush()
        print("  flush: OK")
    except Exception as exc:
        print(f"  flush raised: {exc!r}")


def probe_d_score_current_trace() -> None:
    """D) After an LLM call, attach a custom score to the current trace.
    Uses the v3 high-level API rather than create_score(trace_id=...).
    """
    print("\n=== D) Score current trace ===")
    from langchain_core.messages import HumanMessage
    from langfuse.langchain import CallbackHandler

    from autoresearch.config import AutoresearchConfig, LangfuseConfig, LLMConfig
    from autoresearch.llm.client import build_llm
    from schemas.shared import Budget

    cfg = AutoresearchConfig(
        llm=LLMConfig(provider="openai", model="openai/gpt-4o-mini", timeout=60),
        budget=Budget(max_iterations=1, max_wall_seconds=60.0),
        langfuse=LangfuseConfig(enabled=True),
    )
    handler = CallbackHandler()
    llm = build_llm(cfg, handler)
    response = llm.invoke([HumanMessage(content="Reply with exactly one word: 'pong'")])
    print(f"  content: {getattr(response, 'content', response)!r}")

    from langfuse import get_client
    client = get_client()

    # Try every plausible v3 score API; report which works.
    candidates = [
        ("score_current_trace", lambda: client.score_current_trace(name="probe_score", value=0.42, comment="probe-D")),
        ("score_current_span",  lambda: client.score_current_span(name="probe_score", value=0.42, comment="probe-D")),
        ("update_current_trace(metadata=...)", lambda: client.update_current_trace(metadata={"probe_score": 0.42})),
    ]
    for label, fn in candidates:
        try:
            fn()
            print(f"  {label}: OK")
        except AttributeError as exc:
            print(f"  {label}: NOT AVAILABLE ({exc})")
        except Exception as exc:
            print(f"  {label}: raised {exc!r}")

    try:
        client.flush()
        print("  flush: OK")
    except Exception as exc:
        print(f"  flush raised: {exc!r}")


def probe_e_sequential_calls() -> None:
    """E) Three sequential LLM calls with the SAME handler instance.
    Symptom reported: only the first is visible in Langfuse, and even that
    one has no response. This probe reproduces that path.
    """
    print("\n=== E) Three sequential LLM calls, same handler ===")
    from langchain_core.messages import HumanMessage
    from langfuse import get_client
    from langfuse.langchain import CallbackHandler

    from autoresearch.config import AutoresearchConfig, LangfuseConfig, LLMConfig
    from autoresearch.llm.client import build_llm
    from schemas.shared import Budget

    cfg = AutoresearchConfig(
        llm=LLMConfig(provider="openai", model="openai/gpt-4o-mini", timeout=60),
        budget=Budget(max_iterations=1, max_wall_seconds=60.0),
        langfuse=LangfuseConfig(enabled=True),
    )
    handler = CallbackHandler()
    llm = build_llm(cfg, handler)
    for i in range(3):
        msg = f"Say only the word 'iter{i}'."
        resp = llm.invoke([HumanMessage(content=msg)])
        print(f"  iter{i}: content={getattr(resp, 'content', resp)!r}, "
              f"handler.trace_id={getattr(handler, 'trace_id', '<n/a>')!r}")
    get_client().flush()
    print("  flush: OK")


def probe_f_structured_output() -> None:
    """F) Test with_structured_output — the path used by task_inference.
    Does the callback survive .with_structured_output() rebinding?
    """
    print("\n=== F) with_structured_output trace ===")
    from langfuse import get_client
    from langfuse.langchain import CallbackHandler
    from pydantic import BaseModel

    from autoresearch.config import AutoresearchConfig, LangfuseConfig, LLMConfig
    from autoresearch.llm.client import build_llm
    from schemas.shared import Budget

    class Tiny(BaseModel):
        word: str

    cfg = AutoresearchConfig(
        llm=LLMConfig(provider="openai", model="openai/gpt-4o-mini", timeout=60),
        budget=Budget(max_iterations=1, max_wall_seconds=60.0),
        langfuse=LangfuseConfig(enabled=True),
    )
    handler = CallbackHandler()
    llm = build_llm(cfg, handler)
    chain = llm.with_structured_output(Tiny)
    res = chain.invoke("Return JSON {'word': 'pong'}")
    print(f"  result: {res!r}")
    print(f"  handler.trace_id: {getattr(handler, 'trace_id', '<n/a>')!r}")
    get_client().flush()
    print("  flush: OK")


def probe_g_explicit_callbacks_per_invoke() -> None:
    """G) Bypass with_config — pass callbacks explicitly on each .invoke().
    If this works while D/E don't, the bug is in with_config propagation.
    """
    print("\n=== G) callbacks via .invoke(config=...) ===")
    from langchain_core.messages import HumanMessage
    from langfuse import get_client
    from langfuse.langchain import CallbackHandler

    from autoresearch.config import AutoresearchConfig, LangfuseConfig, LLMConfig
    from autoresearch.llm.client import build_llm
    from schemas.shared import Budget

    cfg = AutoresearchConfig(
        llm=LLMConfig(provider="openai", model="openai/gpt-4o-mini", timeout=60),
        budget=Budget(max_iterations=1, max_wall_seconds=60.0),
        langfuse=LangfuseConfig(enabled=True),
    )
    handler = CallbackHandler()
    # NOTE: build with langfuse_handler=None — handler is passed per call below.
    llm = build_llm(cfg, None)
    for i in range(3):
        resp = llm.invoke(
            [HumanMessage(content=f"Say only 'iter{i}'.")],
            config={"callbacks": [handler]},
        )
        print(f"  iter{i}: content={getattr(resp, 'content', resp)!r}")
    get_client().flush()
    print("  flush: OK")


if __name__ == "__main__":
    probe_a_handler_no_args()
    probe_b_get_client()
    probe_c_single_llm_call()
    probe_e_sequential_calls()
    probe_f_structured_output()
    probe_g_explicit_callbacks_per_invoke()
    # Skipping D until E/F/G clarify the trace-context behaviour.
