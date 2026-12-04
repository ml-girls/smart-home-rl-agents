# src

The SimuHome code, taken from upstream with only small environment-variable knobs added (sampling temperature and seed, token caps, trace logging, embedding settings, evaluator checkpoint stride). Prompts and tool descriptions are unchanged.

- `simulator/`: the smart-home simulator (Matter device clusters, devices, aggregators) served as a FastAPI app.
- `agents/`: the ReAct agent, its tools and the OpenAI-compatible model provider used to talk to vLLM.
- `pipelines/episode_generation/`: builds benchmark-style episodes for each query type.
- `pipelines/episode_evaluation/`: the official per-query-type evaluators that produce success scores.
- `cli/`: the `simuhome` command (`eval-start`, `episode`, server management) declared in `pyproject.toml`.
- `clients/`: HTTP client for the simulator.

Our own code is in `scripts/`; `scripts/metrics.py` reuses the evaluator helpers from here.
