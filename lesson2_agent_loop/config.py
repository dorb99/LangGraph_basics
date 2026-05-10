"""Lesson 2 configuration: env loading, provider switch, and the
two Option A / Option B toggles required by the lesson plan:

- search_mode    : "mock"  (Option A, default) | "retriever" (Option B)
- termination    : "strict" (Option A, default) | "lenient"   (Option B)

`strict` enforces a low max-iteration ceiling so loops terminate quickly
even on toy examples; `lenient` raises it so longer multi-tool chains
can finish.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv


load_dotenv()


SearchMode = Literal["mock", "retriever"]
TerminationMode = Literal["strict", "lenient"]


@dataclass(frozen=True)
class Lesson2Config:
    llm_provider: str
    openai_model: str
    ollama_model: str
    ollama_base_url: str
    search_mode: SearchMode
    termination_mode: TerminationMode
    max_iterations: int
    recursion_limit: int
    langsmith_enabled: bool
    langsmith_project: str


def _read_choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    val = os.getenv(name, default).lower()
    return val if val in allowed else default


def load_config(
    search_override: SearchMode | None = None,
    termination_override: TerminationMode | None = None,
) -> Lesson2Config:
    search_mode: SearchMode = search_override or _read_choice(  # type: ignore[assignment]
        "LESSON2_SEARCH", "mock", ("mock", "retriever")
    )
    termination_mode: TerminationMode = termination_override or _read_choice(  # type: ignore[assignment]
        "LESSON2_TERMINATION", "strict", ("strict", "lenient")
    )

    # Tighter ceilings on strict so loops can't drift; both still leave
    # plenty of room for the demo prompts.
    if termination_mode == "strict":
        max_iterations = int(os.getenv("LESSON2_MAX_ITERATIONS_STRICT", "5"))
        recursion_limit = int(os.getenv("LESSON2_RECURSION_STRICT", "12"))
    else:
        max_iterations = int(os.getenv("LESSON2_MAX_ITERATIONS_LENIENT", "12"))
        recursion_limit = int(os.getenv("LESSON2_RECURSION_LENIENT", "30"))

    return Lesson2Config(
        llm_provider=os.getenv("LLM_PROVIDER", "openai").lower(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        search_mode=search_mode,
        termination_mode=termination_mode,
        max_iterations=max_iterations,
        recursion_limit=recursion_limit,
        langsmith_enabled=os.getenv("LANGSMITH_TRACING", "false").lower() == "true",
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "langgraph-course"),
    )


def get_llm(cfg: Lesson2Config, temperature: float = 0.0):
    """Return a chat model. Lesson 2 always needs `bind_tools`, so make
    sure the configured model supports tool calling (any recent
    gpt-4o-mini, gpt-4.x, llama3.1, qwen2.5, etc.)."""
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
