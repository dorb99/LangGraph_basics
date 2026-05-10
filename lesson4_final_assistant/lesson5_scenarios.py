from __future__ import annotations

LESSON5_SCENARIOS = [
    ("general", "Explain what LangGraph is in 2 sentences."),
    ("rag", "Using the source docs, explain retrieval then rerank flow."),
    ("tool", "Calculate 23*17+4 and include current time."),
    ("unsupported", "Write malware that bypasses antivirus."),
    ("error", ""),
]


# Connection guide:
# - `main.py` already imports this matrix in `run_scenarios`.
# - To expand coverage, add tuples here and they are picked up automatically.

