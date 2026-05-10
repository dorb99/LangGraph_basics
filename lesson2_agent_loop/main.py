"""Lesson 2 Typer entrypoint.

Run from the repo root:

    python -m lesson2_agent_loop.main run -m "What is 23 * 17 plus 4?"
    python -m lesson2_agent_loop.main run -m "Explain LangGraph briefly" --search retriever
    python -m lesson2_agent_loop.main demo
    python -m lesson2_agent_loop.main stream -m "Multiply 12 by 7, then search for 'tool node'"
"""
from __future__ import annotations

from typing import Optional

import typer
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from rich.console import Console
from rich.table import Table

from .builder import build_graph
from .config import SearchMode, TerminationMode, load_config


app = typer.Typer(
    add_completion=False,
    help="Lesson 2 - Agent Loop: tool-using agent with iteration guards.",
)
console = Console()


DEMO_PROMPTS: list[str] = [
    "What is 23 * 17 plus 4?",
    "Explain in one sentence what LangGraph is.",
    "First multiply 12 by 7, then search for 'tool node' and summarize.",
    "Just say hi - no tools needed.",
]


def _initial_state(prompt: str) -> dict:
    return {"messages": [HumanMessage(content=prompt)], "iteration_count": 0}


def _format_message(msg) -> str:
    """Compact one-line description of a message for table rendering."""
    if isinstance(msg, HumanMessage):
        return f"[Human] {msg.content}"
    if isinstance(msg, AIMessage):
        if msg.tool_calls:
            calls = ", ".join(
                f"{tc['name']}({tc['args']})" for tc in msg.tool_calls
            )
            return f"[AI tool_calls] {calls}"
        return f"[AI] {msg.content}"
    if isinstance(msg, ToolMessage):
        return f"[Tool {msg.name}] {msg.content}"
    return f"[{type(msg).__name__}] {getattr(msg, 'content', msg)!r}"


def _render_run(prompt: str, final_state: dict, cfg) -> None:
    table = Table(title="Lesson 2 - Agent Loop", show_lines=True)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Message", overflow="fold", max_width=110)

    for i, msg in enumerate(final_state["messages"]):
        table.add_row(str(i), _format_message(msg))

    console.print(table)
    iters = final_state.get("iteration_count", 0)
    console.print(
        f"[bold]Iterations[/bold]={iters}/{cfg.max_iterations}  "
        f"[bold]RecursionLimit[/bold]={cfg.recursion_limit}  "
        f"[bold]Search[/bold]={cfg.search_mode}  "
        f"[bold]Termination[/bold]={cfg.termination_mode}"
    )


def _print_header(cfg) -> None:
    console.print(
        f"[bold]Provider[/bold]={cfg.llm_provider}  "
        f"[bold]Search[/bold]={cfg.search_mode}  "
        f"[bold]Termination[/bold]={cfg.termination_mode}  "
        f"[bold]LangSmith[/bold]={'on' if cfg.langsmith_enabled else 'off'}"
        f"  [dim]project={cfg.langsmith_project}[/dim]"
    )


@app.command()
def run(
    message: str = typer.Option(
        ..., "--message", "-m", help="User prompt to send to the agent."
    ),
    search: Optional[SearchMode] = typer.Option(
        None,
        "--search",
        "-s",
        help="Override search tool: 'mock' (Option A) or 'retriever' (Option B).",
        case_sensitive=False,
    ),
    termination: Optional[TerminationMode] = typer.Option(
        None,
        "--termination",
        "-t",
        help="Override termination policy: 'strict' (low caps) or 'lenient'.",
        case_sensitive=False,
    ),
) -> None:
    """Run the agent loop on a single message and print the full message log."""
    cfg = load_config(search_override=search, termination_override=termination)
    _print_header(cfg)
    graph = build_graph(cfg)

    final = graph.invoke(
        _initial_state(message),
        config={"recursion_limit": cfg.recursion_limit},
    )
    _render_run(message, final, cfg)


@app.command()
def demo(
    search: Optional[SearchMode] = typer.Option(None, "--search", "-s", case_sensitive=False),
    termination: Optional[TerminationMode] = typer.Option(
        None, "--termination", "-t", case_sensitive=False
    ),
) -> None:
    """Run a curated set of prompts that exercise: pure tool, pure search,
    multi-tool chain, and zero-tool conversation."""
    cfg = load_config(search_override=search, termination_override=termination)
    _print_header(cfg)
    graph = build_graph(cfg)

    summary = Table(title="Lesson 2 - Demo Summary", show_lines=True)
    summary.add_column("Prompt", overflow="fold", max_width=45)
    summary.add_column("Iters", justify="right")
    summary.add_column("Tools used", overflow="fold", max_width=30)
    summary.add_column("Final answer", overflow="fold", max_width=60)

    for prompt in DEMO_PROMPTS:
        final = graph.invoke(
            _initial_state(prompt),
            config={"recursion_limit": cfg.recursion_limit},
        )
        tools_used = sorted(
            {m.name for m in final["messages"] if isinstance(m, ToolMessage)}
        )
        last_ai = next(
            (
                m
                for m in reversed(final["messages"])
                if isinstance(m, AIMessage) and not m.tool_calls
            ),
            None,
        )
        summary.add_row(
            prompt,
            str(final.get("iteration_count", 0)),
            ", ".join(tools_used) if tools_used else "-",
            (last_ai.content if last_ai else "(no final answer)") or "-",
        )

    console.print(summary)


@app.command()
def stream(
    message: str = typer.Option(..., "--message", "-m"),
    search: Optional[SearchMode] = typer.Option(None, "--search", "-s", case_sensitive=False),
    termination: Optional[TerminationMode] = typer.Option(
        None, "--termination", "-t", case_sensitive=False
    ),
) -> None:
    """Stream node-by-node so you can watch the agent->tools->agent cycle live."""
    cfg = load_config(search_override=search, termination_override=termination)
    _print_header(cfg)
    graph = build_graph(cfg)

    console.print(f"\n[bold]Streaming[/bold] message: {message!r}\n")
    for step in graph.stream(
        _initial_state(message),
        config={"recursion_limit": cfg.recursion_limit},
    ):
        for node, partial in step.items():
            new_msgs = partial.get("messages", []) if isinstance(partial, dict) else []
            console.print(f"[yellow]{node}[/yellow]:")
            for msg in new_msgs:
                console.print(f"  {_format_message(msg)}")


if __name__ == "__main__":
    app()
