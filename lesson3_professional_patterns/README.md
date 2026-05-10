# Lesson 3 - Professional LangGraph Patterns

Standalone Typer app for checkpointing, pause/resume with human review, and stream inspection.

## What you'll learn

- Build a `StateGraph` with typed state and a quality-gated branch.
- Persist runs with a sqlite checkpointer and `thread_id`.
- Pause for review using `interrupt()` and continue with `Command(resume=...)`.
- Compare two quality strategies:
  - Option A (default): `rule`
  - Option B: `llm`

## Prerequisites

From the repo root (same as the other lessons), install once:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Edit .env with your keys
```

The root `requirements.txt` includes `langgraph-checkpoint-sqlite` (required for this lesson). The copy in this folder lists the same stack if you prefer a quick reference.

## Run in 60 seconds

From the repo root:

```bash
# 1) Run a prompt
python -m lesson3_professional_patterns.main run "Explain why checkpointing helps reliability."

# 2) If interrupted, resume using the returned thread id
python -m lesson3_professional_patterns.main resume <thread-id> "Add one practical example and be shorter."
```

Expected result:

- First command either prints a final result table or pauses for review.
- If paused, output includes `thread_id` and an interrupt payload.
- Resume command prints final response with the applied feedback.

## Key files

- `main.py` - Typer CLI entrypoint (`run`, `resume`, `inspect-stream`)
- `state.py` - Graph state schema
- `nodes.py` - Draft, quality, review, feedback, and final nodes
- `routes.py` - Conditional routing logic
- `builder.py` - Graph assembly and checkpointer compile
- `config.py` - Provider/model/strategy config

## Additional commands

Inspect stream output:

```bash
python -m lesson3_professional_patterns.main inspect-stream "Describe interrupt/resume in LangGraph."
```

Use LLM quality judge (Option B):

```bash
python -m lesson3_professional_patterns.main run "Write a very short answer on thread_id usage." --quality-strategy llm
```

Switch provider/model:

```bash
python -m lesson3_professional_patterns.main run "What is Command(resume=...)?" --provider ollama --model llama3.1:8b
```
