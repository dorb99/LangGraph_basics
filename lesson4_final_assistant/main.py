from __future__ import annotations

import uuid
from typing import Any
from typing import Optional

import typer
from langgraph.types import Command
from rich.console import Console
from rich.table import Table

from .builder import build_graph
from .config import QualityMode, RouterMode, load_config
from .lesson5_scenarios import LESSON5_SCENARIOS

app = typer.Typer(help="Lesson 4 final controlled assistant + Lesson 5 extensions.")
console = Console()


def _invoke_once(
    prompt: str,
    router_mode: RouterMode,
    quality_mode: QualityMode,
    review_enabled: bool,
    thread_id: Optional[str] = None,
):
    cfg = load_config(
        router_override=router_mode,
        quality_override=quality_mode,
        review_enabled=review_enabled,
    )
    graph = build_graph(cfg)
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    result = graph.invoke({"user_input": prompt}, config=config)
    return result, config["configurable"]["thread_id"]


def _resume_once(
    thread_id: str,
    feedback: str,
    router_mode: RouterMode,
    quality_mode: QualityMode,
):
    cfg = load_config(
        router_override=router_mode,
        quality_override=quality_mode,
        review_enabled=True,
    )
    graph = build_graph(cfg)
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(Command(resume=feedback), config=config)
    return result


def _interrupt_value(result: dict[str, Any]) -> dict[str, Any]:
    payload = result.get("__interrupt__")
    if not payload:
        return {}
    first = payload[0]
    value = getattr(first, "value", None)
    if isinstance(value, dict):
        return value
    return {}


@app.command()
def run(
    prompt: str = typer.Argument(..., help="User prompt to route through the assistant."),
    router: RouterMode = typer.Option("rule", help="Router mode: rule (A) or llm (B)."),
    quality: QualityMode = typer.Option("rule", help="Quality mode: rule (A) or llm (B, lesson 5 module)."),
    review_enabled: bool = typer.Option(False, help="Enable lesson-5 human review branch and checkpointing."),
    interactive_review: bool = typer.Option(
        True,
        help="If interrupted for review, ask for feedback and auto-resume in the same run.",
    ),
):
    """Run one controlled assistant request."""
    result, thread_id = _invoke_once(prompt, router, quality, review_enabled)

    if "__interrupt__" in result and review_enabled and interactive_review:
        interrupt_data = _interrupt_value(result)
        console.print("[yellow]Execution paused for human review.[/yellow]")
        console.print(f"[cyan]thread_id:[/cyan] {thread_id}")
        if interrupt_data:
            preview = Table(title="Review Context")
            preview.add_column("Field")
            preview.add_column("Value")
            preview.add_row("draft_response", str(interrupt_data.get("draft_response", "")))
            preview.add_row("quality_score", str(interrupt_data.get("quality_score", "")))
            preview.add_row("quality_reason", str(interrupt_data.get("quality_reason", "")))
            console.print(preview)
        feedback = typer.prompt("Enter human review feedback")
        result = _resume_once(thread_id, feedback, router, quality)

    table = Table(title="Lesson 4/5 Run Result")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Thread ID", thread_id)
    table.add_row("Route", str(result.get("route")))
    table.add_row("Quality Score", str(result.get("quality_score")))
    table.add_row("Needs Review", str(result.get("needs_review")))
    table.add_row("Final Response", str(result.get("final_response")))
    console.print(table)


@app.command()
def resume(
    thread_id: str = typer.Argument(..., help="Thread id from an interrupted run."),
    feedback: str = typer.Argument(..., help="Human feedback to continue execution."),
    router: RouterMode = typer.Option("rule", help="Router mode used in the original run."),
    quality: QualityMode = typer.Option("rule", help="Quality mode used in the original run."),
):
    """Resume a paused review checkpoint (lesson 5 flow)."""
    result = _resume_once(thread_id, feedback, router, quality)

    table = Table(title="Lesson 4/5 Resume Result")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Thread ID", thread_id)
    table.add_row("Route", str(result.get("route")))
    table.add_row("Quality Score", str(result.get("quality_score")))
    table.add_row("Needs Review", str(result.get("needs_review")))
    table.add_row("Human Feedback", str(result.get("human_feedback")))
    table.add_row("Final Response", str(result.get("final_response")))
    console.print(table)


@app.command()
def run_scenarios(
    router: RouterMode = typer.Option("rule"),
    quality: QualityMode = typer.Option("rule"),
    review_enabled: bool = typer.Option(False),
):
    """Run the 5-scenario matrix required by lesson 5."""
    table = Table(title="Lesson 5 Scenario Matrix")
    table.add_column("Scenario")
    table.add_column("Route")
    table.add_column("Result")
    for name, prompt in LESSON5_SCENARIOS:
        result, _ = _invoke_once(prompt, router, quality, review_enabled)
        table.add_row(name, str(result.get("route")), str(result.get("final_response")))
    console.print(table)


if __name__ == "__main__":
    app()

