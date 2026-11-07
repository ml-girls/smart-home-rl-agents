"""Turn successful SimuHome ReAct trajectories into SFT chat data.

Rebuilds the exact message list the ReAct agent saw (system prompt with tool table,
one-shot demo, task prompt, then assistant/observation turns) and writes one example
per assistant turn: {"messages": [...prefix..., {"role": "assistant", ...}]}.
Train with completion-only loss so only the final assistant turn is learned.

Run from the SimuHome repo root so its modules import:
  cd SimuHome-main && uv run python ../smart-home-rl-agents/scripts/build_sft_data.py \
      --runs experiments/teacher_* --episodes data/train/*/episodes --out ../sft/train.jsonl
"""
import argparse
import glob
import json
from pathlib import Path

from prompts.agents.react import SYSTEM_PROMPT, USER_PROMPT
from src.agents.strategies.react_agent import ReActAgent
from src.agents.tools import render_tool_markdown_table

OBS_PREFIX = "observation:"


def prefix_messages(episode: dict) -> list[dict]:
    one_shot = [{"role": m.role, "content": m.content} for m in ReActAgent(None)._build_one_shot_prompt()]
    task = USER_PROMPT.format(
        user_query=episode["query"],
        user_location=episode.get("user_location") or "None",
        current_time=episode["initial_home_config"].get("base_time") or "None",
    )
    return [{"role": "system", "content": SYSTEM_PROMPT.format(tools=render_tool_markdown_table())},
            *one_shot, {"role": "user", "content": task}]


def examples(result: dict, episode: dict) -> list[dict]:
    raw, steps = result["raw_responses"], result["steps"]
    # ponytail: skip trajectories with invalid/retried turns; their error observations aren't logged per turn.
    if len(raw) != len(steps):
        return []
    msgs, out = prefix_messages(episode), []
    for text, step in zip(raw, steps):
        out.append({"messages": [*msgs, {"role": "assistant", "content": text}]})
        msgs = [*msgs, {"role": "assistant", "content": text}]
        if step["observation"] is not None:
            msgs.append({"role": "user", "content": f"{OBS_PREFIX} {json.dumps(step['observation'], ensure_ascii=False)}"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="eval run dirs (experiments/<run_id>)")
    ap.add_argument("--episodes", nargs="+", required=True, help="dirs holding the episode JSONs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    episodes = {p.name: p for d in args.episodes for p in Path(d).glob("*.json")}
    n_ok = n_total = n_mismatch = 0
    rows = []
    for f in (p for d in args.runs for p in Path(d).rglob("*_seed_*.json")):
        result = json.loads(f.read_text())
        if "evaluation_result" not in result or f.name not in episodes:
            continue
        episode = json.loads(episodes[f.name].read_text())
        # Filenames repeat across episode sets (e.g. benchmark vs train seeds), so check content too.
        if result.get("query") != episode["query"]:
            n_mismatch += 1
            continue
        n_total += 1
        if result["evaluation_result"].get("score") != 1:
            continue
        ex = examples(result, episode)
        n_ok += bool(ex)
        rows += ex
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{n_ok}/{n_total} successful trajectories -> {len(rows)} examples -> {args.out}"
          f" ({n_mismatch} results skipped: query differs from same-named episode)")


if __name__ == "__main__":
    main()
