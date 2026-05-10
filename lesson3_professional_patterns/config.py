import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()

@dataclass(frozen=True)
class AppConfig:
    provider: str
    model_name: str
    quality_strategy: str
    sqlite_path: str
    langsmith_project: str


def load_config(
    provider: str = "openai",
    model_name: str | None = None,
    quality_strategy: str = "rule",
    sqlite_path: str = "lesson3_checkpoint.sqlite",
) -> AppConfig:
    provider_normalized = provider.strip().lower()
    if provider_normalized not in {"openai", "ollama"}:
        raise ValueError("provider must be one of: openai, ollama")

    if model_name:
        selected_model = model_name
    else:
        selected_model = "gpt-4o-mini" if provider_normalized == "openai" else "llama3.1:8b"

    quality_normalized = quality_strategy.strip().lower()
    if quality_normalized not in {"rule", "llm"}:
        raise ValueError("quality_strategy must be one of: rule, llm")

    project_name = os.getenv("LANGSMITH_PROJECT", "lesson3_professional_patterns")
    return AppConfig(
        provider=provider_normalized,
        model_name=selected_model,
        quality_strategy=quality_normalized,
        sqlite_path=sqlite_path,
        langsmith_project=project_name,
    )
