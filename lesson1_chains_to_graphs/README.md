# Lesson 1 — Chains to Graphs

A standalone Typer app that builds a request router with `StateGraph`,
fixed and conditional edges, and `invoke()` / `stream()`.

## Architecture

```mermaid
flowchart TD
    startNode[START] --> parseNode[parse]
    parseNode --> classifyNode[classify]
    classifyNode -->|"billing"| billingNode[handle_billing]
    classifyNode -->|"technical"| technicalNode[handle_technical]
    classifyNode -->|"sales"| salesNode[handle_sales]
    classifyNode -->|"default"| defaultNode[handle_default]
    billingNode --> endNode[END]
    technicalNode --> endNode
    salesNode --> endNode
    defaultNode --> endNode
```

## Files

| File | Role |
|------|------|
| `state.py` | `GraphState` TypedDict + `initial_state()` helper |
| `nodes.py` | `parse_input`, both classifier options, four handlers |
| `routes.py` | Pure `route_by_intent` function |
| `builder.py` | Wires nodes + edges and compiles the graph |
| `config.py` | Env loading, provider switch, classifier toggle |
| `main.py` | Typer CLI: `run`, `stream` |

## Option A vs Option B (classifier)

| Option | Implementation | When to use |
|--------|----------------|-------------|
| A (default) | `option_a_classify_intent` — keyword match | Offline, deterministic, free |
| B | `make_option_b_classify_intent` — LLM call | When intent is fuzzier than keywords can capture |

Switch options by either:

- CLI flag — `--classifier llm` (overrides `.env` for that run)
- Env var — set `LESSON1_CLASSIFIER=llm` in `.env`

The graph structure is byte-identical between options; only the
`classify` node's body changes. That's the point of the lesson.

## Run

From the repo root (`LangGraph/`):

```bash
# Run all four default scenarios (one per route) with rule-based classifier
python -m lesson1_chains_to_graphs.main run

# Single message, LLM classifier
python -m lesson1_chains_to_graphs.main run -m "I want a refund" -c llm

# Stream node-by-node for debugging
python -m lesson1_chains_to_graphs.main stream -m "my app keeps crashing"
```

Expected result:

- `run` prints a table with `Input`, `Intent`, `Node Path`, and `Response`.
- `stream` prints each fired node and its partial state update.
- With default scenarios, you should see all major routes exercised in one run.

## Default behavior and toggle

- Default classifier is `rule` (Option A) unless changed in `.env`.
- Use `--classifier llm` for one-off runs without changing global lesson settings.

## LangSmith

If `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set, every
`invoke()` and `stream()` call is traced under
`LANGSMITH_PROJECT` (default `langgraph-course`).
