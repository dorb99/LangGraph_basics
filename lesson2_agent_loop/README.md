# Lesson 2 - Agent Loop

A standalone Typer app implementing the classic agent loop:
`agent -> tools -> agent -> ... -> END`, with `MessagesState`,
`@tool`-decorated functions, `bind_tools`, the prebuilt `ToolNode`, and
`should_continue` as the conditional edge. Includes both an iteration
counter (`AgentState.iteration_count`) and LangGraph's
`recursion_limit` as defense-in-depth against runaway loops.

## Architecture

```mermaid
flowchart TD
    startNode[START] --> agentNode[agent]
    agentNode --> decision{should_continue}
    decision -->|"tool_calls"| toolsNode[tools]
    decision -->|"final_answer"| endNode[END]
    toolsNode --> agentNode
```

## Files

| File | Role |
|------|------|
| `state.py` | `AgentState(MessagesState)` with `iteration_count` |
| `tools.py` | `calculator`, both `option_*_search` impls, `build_search_tool`, `build_tools` |
| `nodes.py` | `make_agent_node` factory (LLM bound to tools, iteration ceiling) |
| `routes.py` | `should_continue` |
| `builder.py` | Wires agent + `ToolNode` + back-edge and compiles |
| `config.py` | Env loading, provider switch, both Option toggles, iteration caps |
| `main.py` | Typer CLI: `run`, `demo`, `stream` |

## Tools

| Tool name (visible to LLM) | Behavior | Notes |
|----------------------------|----------|-------|
| `calculator` | Safe arithmetic via whitelisted `eval` | Always available |
| `search` | Either Option A (mock) or Option B (retriever) | Renamed at build time so the LLM sees a stable name |

## Option toggles (per the lesson plan)

### Search tool

| Option | What it does | When to pick it |
|--------|--------------|-----------------|
| A `mock` (default) | Returns hardcoded snippets keyed by substrings | Fully offline demo, deterministic |
| B `retriever` | Token-overlap retrieval over an in-memory doc list | RAG-flavored without Chroma yet |

### Termination policy

| Option | `max_iterations` | `recursion_limit` | When to pick it |
|--------|------------------|-------------------|-----------------|
| A `strict` (default) | 5 | 12 | Tight cap, surfaces loop bugs fast |
| B `lenient` | 12 | 30 | Long multi-tool chains |

Override either via env (`LESSON2_SEARCH`, `LESSON2_TERMINATION`) or
CLI flag (`--search`, `--termination`).

## Run

From the repo root:

```bash
# Single arithmetic prompt (calculator tool fires)
python -m lesson2_agent_loop.main run -m "What is 23 * 17 plus 4?"

# Search-only prompt with retriever-backed tool
python -m lesson2_agent_loop.main run -m "Explain LangGraph briefly" --search retriever

# Full canned demo across all four prompt types
python -m lesson2_agent_loop.main demo

# Stream node-by-node to watch the loop live (recommended for debugging)
python -m lesson2_agent_loop.main stream -m "Multiply 12 by 7, then search for 'tool node'"
```

Expected result:

- `run` prints the full message trace (human, AI, tool calls, tool results).
- `demo` prints one summary row per curated prompt.
- `stream` shows node-by-node progression through `agent -> tools -> agent`.

## Defaults and when to switch

- Search default: `mock` (offline and deterministic). Use `retriever` to demo a simple retrieval flavor.
- Termination default: `strict` (quickly exposes loop mistakes). Use `lenient` for longer multi-step tool chains.

## Loop guards

Two layers, both required by the PDF:

1. **`iteration_count`** is bumped inside the agent node. Once it
   exceeds `cfg.max_iterations` the agent emits a fallback final answer
   instead of calling more tools.
2. **`recursion_limit`** is passed to `invoke()` / `stream()` via
   `config={"recursion_limit": N}`, so even a buggy `should_continue`
   can't loop forever.

## LangSmith

Enabled automatically when `LANGSMITH_TRACING=true` and
`LANGSMITH_API_KEY` are set. Each `agent` and `tools` node shows up as
a separate span - exactly what you want when debugging tool dispatch.
