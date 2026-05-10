from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

RouterMode = Literal["rule", "llm"]
QualityMode = Literal["rule", "llm"]


@dataclass(frozen=True)
class Lesson4Config:
    llm_provider: str
    openai_model: str
    ollama_model: str
    ollama_base_url: str
    router_mode: RouterMode
    quality_mode: QualityMode
    langsmith_enabled: bool
    langsmith_project: str
    rag_k: int
    review_enabled: bool
    sqlite_path: str


def load_config(
    router_override: RouterMode | None = None,
    quality_override: QualityMode | None = None,
    review_enabled: bool = False,
) -> Lesson4Config:
    router_mode = (router_override or os.getenv("LESSON4_ROUTER", "rule")).lower()
    if router_mode not in ("rule", "llm"):
        router_mode = "rule"

    quality_mode = (quality_override or os.getenv("LESSON5_QUALITY", "rule")).lower()
    if quality_mode not in ("rule", "llm"):
        quality_mode = "rule"

    return Lesson4Config(
        llm_provider=os.getenv("LLM_PROVIDER", "openai").lower(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        router_mode=router_mode,  # type: ignore[arg-type]
        quality_mode=quality_mode,  # type: ignore[arg-type]
        langsmith_enabled=os.getenv("LANGSMITH_TRACING", "false").lower() == "true",
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "langgraph-course"),
        rag_k=int(os.getenv("LESSON4_RAG_K", "3")),
        review_enabled=review_enabled,
        sqlite_path=os.getenv("LESSON4_SQLITE_PATH", "lesson4_checkpoint.sqlite"),
    )


def get_llm(cfg: Lesson4Config, temperature: float = 0.0):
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
    raise ValueError(f"Unsupported LLM_PROVIDER={cfg.llm_provider!r}.")

