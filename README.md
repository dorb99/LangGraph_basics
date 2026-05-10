# LangGraph Staged Lesson Projects

Five standalone LangGraph projects, each its own Typer app. Build sequentially.

| # | Folder | Topic | Status |
|---|--------|-------|--------|
| 1 | `lesson1_chains_to_graphs/` | StateGraph basics + rule/LLM router | Built |
| 2 | `lesson2_agent_loop/` | Agent loop with tools + recursion guard | Built |
| 3 | `lesson3_professional_patterns/` | Checkpointer + interrupts + review | Built |
| 4 | `lesson4_final_assistant/` | Controlled assistant skeleton + RAG | Built |
| 5 | `lesson5_completion/` | Presentation-ready completion | Built as modules inside lesson4 |

## Setup (once)

```bash
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# then edit .env with real keys
```

## Running a lesson

Always run from the repo root (`LangGraph/`) so packages resolve cleanly:

```bash
python -m lesson1_chains_to_graphs.main run
python -m lesson2_agent_loop.main run "What is 23 * 17 plus 4?"
python -m lesson3_professional_patterns.main run "Explain why checkpointing helps reliability."
python -m lesson4_final_assistant.main run "Explain LangGraph simply"
```

Each lesson README has its own command list, scenarios, and Option A / Option B toggles.

## Shared standards

- LangSmith is active whenever `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set in `.env`.
- The LLM provider is config-swappable via `LLM_PROVIDER` (`openai` or `ollama`) — no code change needed.
- Every comparable approach exposes both `option_a_*` and `option_b_*` implementations, with a config flag to switch.
- Typer/Rich usage is intentionally minimal (`Console`, `Table`, simple commands) so the LangGraph code stays the focus.
