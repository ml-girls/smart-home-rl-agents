# src: the SimuHome benchmark (upstream code)

This folder is **not our code**. It is the [SimuHome](https://openreview.net/forum?id=LCS1WsGvha) benchmark (ICLR 2026), copied into this repository so that every run uses exactly the same simulator, agent and evaluator. It simulates the home, runs the agent, and grades it. Our own code, which trains the agent and analyses the results, is in [`../scripts/`](../scripts/).

| Folder | What it does |
|---|---|
| `simulator/` | The simulated home: Matter-protocol devices (lights, air conditioners, appliances with running cycles, and more) whose state changes over time (a dishwasher counts down its cycle, an AC changes temperature), and the scheduler that runs workflows at a set time. Served as a web API |
| `agents/` | The ReAct agent the model plays: its loop (thought, tool call, tool result), its tools (read a device, run a command, schedule a workflow, look up device documentation) and the client that sends prompts to the model server |
| `pipelines/` | Generates episodes for each query type, and the official evaluators that fast-forward virtual time and decide whether an episode succeeded |
| `cli/` | The `simuhome` command-line tool used to start the simulator, generate episodes and run evaluations |
| `clients/` | The HTTP client that the agent and evaluator use to talk to the simulator |

## What we changed

The prompts, tools, episodes and scoring rules are unchanged, so our benchmark numbers are comparable with the SimuHome paper. We added:

- **Optional settings read from environment variables**, all off by default: sampling temperature, random seed, token limit and reasoning effort for the model (needed to sample varied RL rollouts), a log of every prompt and reply (used to build training records), an alternative embeddings endpoint for the documentation lookup tool, and a coarser evaluator time step that checks fewer ticks of the ±30 s window. It is used to score RL rollouts and dev runs faster (it can only be stricter, never looser); every benchmark result uses the default step of 1.
- **One robustness fix in the simulator** (`simulator/domain/home.py`): when a scheduled workflow step has malformed arguments, the simulator now records a validation error for that step instead of crashing. The episode is scored normally, and the step counts as failed.
- **Paths** updated to this repository's layout (device documentation in `data/docs/`).
