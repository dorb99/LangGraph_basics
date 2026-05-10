from __future__ import annotations

import json
import os
from uuid import uuid4

import typer
from langgraph.types import Command
from rich.console import Console
from rich.table import Table

from .builder import build_graph
from .config import load_config

app = typer.Typer(help="Lesson 3 - Professional LangGraph Patterns")
console = Console()


def _env_setup(project_name: str) -> None:
    os.environ.setdefault("LANGSMITH_PROJECT", project_name)
    if "LANGSMITH_TRACING" not in os.environ:
        has_key = bool(os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY"))
        os.environ["LANGSMITH_TRACING"] = "true" if has_key else "false"


@app.command()
def run(
    user_input: str = typer.Argument(..., help="The prompt to process."),
    thread_id: str = typer.Option("", help="Optional thread id for checkpoint reuse."),
    provider: str = typer.Option("openai", help="openai or ollama"),
    model: str = typer.Option("", help="Override model name."),
    quality_strategy: str = typer.Option("rule", help="rule or llm"),
    sqlite_path: str = typer.Option("lesson3_checkpoint.sqlite", help="Sqlite checkpoint path."),
) -> None:
    config = load_config(
        provider=provider,
        model_name=model or None,
        quality_strategy=quality_strategy,
        sqlite_path=sqlite_path,
    )
    _env_setup(config.langsmith_project)

    effective_thread_id = thread_id or str(uuid4())
    graph = build_graph(config)
    run_config = {"configurable": {"thread_id": effective_thread_id}}
    result = graph.invoke({"user_input": user_input}, config=run_config)

    if "__interrupt__" in result:
        interrupt_payload = result["__interrupt__"]
        console.print("[yellow]Execution paused for human review.[/yellow]")
        console.print(f"[cyan]thread_id:[/cyan] {effective_thread_id}")
        console.print("[cyan]interrupt payload:[/cyan]")
        console.print_json(data=json.loads(json.dumps(interrupt_payload, default=str)))
        return

    table = Table(title="Lesson 3 Run Result")
    table.add_column("Thread ID")
    table.add_column("Quality Score")
    table.add_column("Needs Review")
    table.add_column("Final Response")
    table.add_row(
        effective_thread_id,
        str(result.get("quality_score", "")),
        str(result.get("needs_review", "")),
        str(result.get("final_response", "")),
    )
    console.print(table)


@app.command()
def resume(
    thread_id: str = typer.Argument(..., help="Thread id returned by run command."),
    feedback: str = typer.Argument(..., help="Human feedback to continue execution."),
    provider: str = typer.Option("openai", help="openai or ollama"),
    model: str = typer.Option("", help="Override model name."),
    quality_strategy: str = typer.Option("rule", help="rule or llm"),
    sqlite_path: str = typer.Option("lesson3_checkpoint.sqlite", help="Sqlite checkpoint path."),
) -> None:
    config = load_config(
        provider=provider,
        model_name=model or None,
        quality_strategy=quality_strategy,
        sqlite_path=sqlite_path,
    )
    _env_setup(config.langsmith_project)

    graph = build_graph(config)
    run_config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(Command(resume=feedback), config=run_config)

    table = Table(title="Lesson 3 Resume Result")
    table.add_column("Thread ID")
    table.add_column("Quality Score")
    table.add_column("Human Feedback")
    table.add_column("Final Response")
    table.add_row(
        thread_id,
        str(result.get("quality_score", "")),
        str(result.get("human_feedback", "")),
        str(result.get("final_response", "")),
    )
    console.print(table)


@app.command("inspect-stream")
def inspect_stream(
    user_input: str = typer.Argument(..., help="The prompt to process."),
    thread_id: str = typer.Option("", help="Optional thread id for checkpoint reuse."),
    provider: str = typer.Option("openai", help="openai or ollama"),
    model: str = typer.Option("", help="Override model name."),
    quality_strategy: str = typer.Option("rule", help="rule or llm"),
    sqlite_path: str = typer.Option("lesson3_checkpoint.sqlite", help="Sqlite checkpoint path."),
) -> None:
    config = load_config(
        provider=provider,
        model_name=model or None,
        quality_strategy=quality_strategy,
        sqlite_path=sqlite_path,
    )
    _env_setup(config.langsmith_project)

    effective_thread_id = thread_id or str(uuid4())
    graph = build_graph(config)
    run_config = {"configurable": {"thread_id": effective_thread_id}}

    console.print(f"[cyan]Streaming events for thread:[/cyan] {effective_thread_id}")
    for event in graph.stream({"user_input": user_input}, config=run_config):
        console.print_json(data=json.loads(json.dumps(event, default=str)))


if __name__ == "__main__":
    app()
