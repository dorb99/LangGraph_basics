"""Lesson 1 Typer entrypoint.

Run from the repo root:

    python -m lesson1_chains_to_graphs.main run
    python -m lesson1_chains_to_graphs.main run --message "my app keeps crashing"
    python -m lesson1_chains_to_graphs.main run --classifier llm
    python -m lesson1_chains_to_graphs.main stream --message "I want a refund"
"""
from __future__ import annotations

from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .builder import build_graph
from .config import ClassifierMode, load_config
from .state import initial_state


app = typer.Typer(
    add_completion=False,
    help="A request router built with StateGraph.",
)
console = Console()


# Default scenarios cover all four routes so a single `run` shows the full
# conditional-edge behavior at a glance.
DEFAULT_SCENARIOS: list[str] = [
    "I have a billing issue with my last invoice",
    "My app keeps crashing on startup",
    "Can you tell me about your pricing plans?",
    "Hi, I just wanted to say hello",
]


def _node_path_from_stream(graph, payload: dict) -> list[str]:
    """Replay the graph with `stream()` to capture which nodes fired,
    in order. Streaming is the lesson's recommended debug tool."""
    path: list[str] = []
    for step in graph.stream(payload):
        path.extend(step.keys())
    return path


def _render_results(rows: list[dict]) -> None:
    table = Table(title="Request Router", show_lines=True)
    table.add_column("Input", style="cyan", overflow="fold", max_width=40)
    table.add_column("Intent", style="magenta")
    table.add_column("Node Path", style="yellow", overflow="fold", max_width=40)
    table.add_column("Response", style="green", overflow="fold", max_width=60)
    for row in rows:
        table.add_row(
            row["input"],
            row["intent"] or "-",
            " -> ".join(row["path"]) if row["path"] else "-",
            row["response"] or "-",
        )
    console.print(table)


@app.command()
def run(
    message: Optional[str] = typer.Option(
        None,
        "--message",
        "-m",
        help="Single message to route. If omitted, runs all default scenarios.",
    ),
    classifier: Optional[ClassifierMode] = typer.Option(
        None,
        "--classifier",
        "-c",
        help="Override classifier mode for this run: 'rule' or 'llm'.",
        case_sensitive=False,
    ),
) -> None:
    """Invoke the graph for one or many inputs and print the result table."""
    cfg = load_config(classifier_override=classifier)
    graph = build_graph(cfg)

    console.print(
        f"[bold]Provider[/bold]={cfg.llm_provider}  "
        f"[bold]Classifier[/bold]={cfg.classifier_mode}  "
        f"[bold]LangSmith[/bold]={'on' if cfg.langsmith_enabled else 'off'}"
        f"  [dim]project={cfg.langsmith_project}[/dim]"
    )

    inputs = [message] if message else DEFAULT_SCENARIOS
    rows: list[dict] = []
    for text in inputs:
        payload = initial_state(text)
        # Use stream() to capture the node path, then invoke() to get the
        # final state. Two passes is fine for a teaching demo — the stream
        # output is the whole point of this lesson.
        path = _node_path_from_stream(graph, payload)
        final = graph.invoke(payload)
        rows.append(
            {
                "input": text,
                "intent": final.get("intent"),
                "path": path,
                "response": final.get("response"),
            }
        )

    _render_results(rows)


@app.command()
def stream(
    message: str = typer.Option(..., "--message", "-m", help="Message to stream."),
    classifier: Optional[ClassifierMode] = typer.Option(
        None, "--classifier", "-c", case_sensitive=False
    ),
) -> None:
    """Stream the graph step-by-step (one chunk per node) for debugging."""
    cfg = load_config(classifier_override=classifier)
    graph = build_graph(cfg)

    console.print(f"[bold]Streaming[/bold] message: {message!r}\n")
    for step in graph.stream(initial_state(message)):
        for node_name, partial in step.items():
            console.print(f"[yellow]{node_name}[/yellow] -> {partial}")


if __name__ == "__main__":
    app()
