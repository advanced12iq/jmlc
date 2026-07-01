from __future__ import annotations

import os

import httpx
from langchain_gigachat.chat_models import GigaChat
from langchain_openai import ChatOpenAI


def build_provider_config(app_config) -> dict:
    provider = app_config.llm.provider
    if provider == "gigachat":
        api_key = (
            app_config.llm.token.get_secret_value()
            if app_config.llm.token else ""
        ) or os.environ.get("GIGACHAT_API_TOKEN", "")
        return {
            "verify_ssl": app_config.llm.verify_ssl,
            "profanity_check": app_config.llm.profanity_check,
            "scope": app_config.llm.scope,
            "api_key": api_key,
        }
    if provider == "openai":
        api_key = (
            app_config.llm.token.get_secret_value()
            if app_config.llm.token else ""
        ) or os.environ.get("OPENAI_API_KEY", "")
        proxy_url = (
            app_config.llm.proxy_url.get_secret_value()
            if app_config.llm.proxy_url else ""
        ) or os.environ.get("OPENAI_PROXY_URL", "")
        return {
            "base_url": app_config.llm.base_url or os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
            "api_key": api_key,
            "proxy_url": proxy_url,
        }
    return {}


def create_llm(config):
    if not hasattr(create_llm, "current_llm"):
        create_llm.current_llm = None
        create_llm.current_signature = None

    configurable = config.get("configurable")

    if not configurable:
        raise ValueError("No configurable LLM config provided")

    signature = (
        configurable.get("provider"),
        configurable.get("model"),
        configurable.get("timeout"),
        configurable.get("temperature"),
        tuple(sorted((configurable.get("provider_config") or {}).items())),
    )

    if (
        create_llm.current_llm is not None
        and signature == create_llm.current_signature
    ):
        return create_llm.current_llm

    provider = configurable["provider"]
    model_name = configurable["model"]
    timeout = configurable["timeout"]
    provider_config = configurable["provider_config"]

    temperature = configurable.get("temperature", 0.3)

    if provider == "gigachat":
        llm = GigaChat(
            credentials=provider_config["api_key"],
            model=model_name,
            scope=provider_config.get("scope"),
            verify_ssl_certs=provider_config.get("verify_ssl", False),
            profanity_check=provider_config.get("profanity_check", False),
            timeout=timeout,
            temperature=temperature,
        )
    elif provider == "openai":
        proxy_url = provider_config['proxy_url'] or None
        llm = ChatOpenAI(
            model_name=model_name,  # type: ignore
            openai_api_key=provider_config['api_key'],  # type: ignore
            base_url=provider_config['base_url'],
            http_client=httpx.Client(proxy=proxy_url) if proxy_url else httpx.Client(),
            max_retries=3,
            temperature=temperature,
            timeout=timeout,
        )

    else:
        raise ValueError("Unknown LLM provider")

    create_llm.current_llm = llm
    create_llm.current_signature = signature

    return llm
