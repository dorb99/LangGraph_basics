# Lesson 4 + 5 Combined Build

This folder keeps Project 4 as the base assistant and adds Project 5 capabilities inside the same codebase.

## What you'll learn

- Build a controlled assistant graph with guarded routing.
- Compare routing modes: `rule` (Option A) vs `llm` (Option B).
- Use multiple paths: general, RAG (`retrieve -> rerank -> draft`), and tool loop (`agent <-> tools`).
- Add a quality gate and optional human review with pause/resume.
- Run a route-by-route scenario matrix for validation.

## Key files

- `main.py` - CLI commands (`run`, `resume`, `run-scenarios`)
- `builder.py` - Graph wiring and compile logic
- `nodes.py` - Core lesson-4 nodes and handlers
- `routes.py` - Conditional route functions
- `lesson5_modules.py` - Review/quality extension nodes (lesson 5)
- `lesson5_scenarios.py` - Required scenario matrix inputs

## Run in 60 seconds

From repository root:

```powershell
# Basic run
python -m lesson4_final_assistant.main run "Explain LangGraph simply"

# Switch router mode
python -m lesson4_final_assistant.main run "Calculate 23*17+4" --router rule

# Run scenario matrix
python -m lesson4_final_assistant.main run-scenarios --router rule --quality rule
```

Expected result:

- `run` prints one result table with route, quality score, and final response.
- `run-scenarios` prints one row per required scenario.

## Defaults and when to switch

### Router mode

- Default: `--router rule` (deterministic and transparent).
- Switch to `--router llm` for fuzzier prompts where keyword routing is weak.

### Quality mode

- Default: `--quality rule` (simple and stable).
- Switch to `--quality llm` when quality criteria become nuanced.

### Review flow

- Default behavior: review disabled.
- Manual two-step review: `--review-enabled --no-interactive-review`, then call `resume`.
- One-command interactive review: `--review-enabled --interactive-review`.

## Review flow examples

Enable lesson-5 review branch + checkpointing:

```powershell
python -m lesson4_final_assistant.main run "Review this short answer" --review-enabled
```

Resume a paused review (manual mode):

```powershell
python -m lesson4_final_assistant.main resume <thread_id> "Your reviewer feedback"
```

Run in one interactive flow (pause -> enter feedback -> final answer):

```powershell
python -m lesson4_final_assistant.main run "Review this short answer" --review-enabled --interactive-review
```

When paused, the CLI shows a `Review Context` table before prompting for feedback.

