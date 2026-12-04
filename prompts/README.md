# prompts

Upstream SimuHome prompts, unchanged. `agents/` holds the ReAct (and HI-agent) system prompts used by `src/agents/`; `qt1/` to `qt4_3/` hold the per-query-type prompts used to generate episodes (`generation.py`) and the LLM-judge prompts the evaluators use (`evaluation.py`). These are Python packages imported by `src/`, so they stay at the repository root.
