"""Lesson 1 configuration: env loading, provider switch, and the
classifier-mode toggle (rule-based Option A vs LLM Option B).

Why a config module: every lesson needs to swap LLM providers and turn
LangSmith on/off without touching graph code, and the lesson plan
requires explicit Option A / Option B toggles.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv


load_dotenv()


ClassifierMode = Literal["rule", "llm"]


@dataclass(frozen=True)
class Lesson1Config:
    llm_provider: str
    openai_model: str
    ollama_model: str
    ollama_base_url: str
    classifier_mode: ClassifierMode
    langsmith_enabled: bool
    langsmith_project: str


def load_config(classifier_override: ClassifierMode | None = None) -> Lesson1Config:
    """Load runtime config from environment, with an optional CLI override
    for the classifier mode (so `--classifier llm` beats the .env default)."""
    env_mode = os.getenv("LESSON1_CLASSIFIER", "rule").lower()
    if env_mode not in ("rule", "llm"):
        env_mode = "rule"
    mode: ClassifierMode = classifier_override or env_mode  # type: ignore[assignment]

    return Lesson1Config(
        llm_provider=os.getenv("LLM_PROVIDER", "openai").lower(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        classifier_mode=mode,
        langsmith_enabled=os.getenv("LANGSMITH_TRACING", "false").lower() == "true",
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "langgraph-course"),
    )


def get_llm(cfg: Lesson1Config, temperature: float = 0.0):
    """Return a chat model instance for the configured provider.

    Imported lazily so the rule-based path never requires LLM packages
    at runtime — keeps Lesson 1's hardcoded option fully offline."""
    if cfg.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=cfg.openai_model, temperature=temperature)
    if cfg.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=cfg.ollama_model,
            base_url=cfg.ollama_base_url,
            temperature=temperature,
        )
    raise ValueError(
        f"Unsupported LLM_PROVIDER={cfg.llm_provider!r}. Use 'openai' or 'ollama'."
    )
