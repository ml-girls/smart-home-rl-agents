"""Single-turn GRPO sanity check on SimuHome's core scheduling skill (TA: "fine-tune in a
simpler setting first"). Runs on Apple Silicon with MLX + LoRA.

Task: given the current time and a QT4-1 request, output the absolute start time of each
requested action (chronological). Gold = episode goals' base_time + at_tick / 10 s, sorted;
predictions are sorted too, so only the set of times matters, not the listing order.
Reward per goal: exp(-max(0, |err| - tol) / 120 s), averaged; 0 if output isn't a JSON list.

GRPO here = one on-policy gradient step per batch, so the PPO ratio is 1 and clipping is a
no-op; advantages are group-normalised rewards; no KL term (beta = 0).

  python toy_grpo.py --episodes <dir> --model mlx-community/Qwen3-4B-Instruct-2507-4bit --out <dir>
"""
import argparse
import json
import math
import random
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers

FMT = "%Y-%m-%d %H:%M:%S"
PROMPT = """Current time: {now}
User request: {query}

For each device action the user requests, give the absolute clock time at which it should start. List the times in chronological order. Reply with only a JSON list of strings formatted "YYYY-MM-DD HH:MM:SS"."""


def load_tasks(ep_dir: str) -> list[dict]:
    tasks = []
    for f in sorted(Path(ep_dir).glob("*_seed_*.json")):
        ep = json.loads(f.read_text())
        base = datetime.strptime(ep["initial_home_config"]["base_time"], FMT)
        goals = sorted(ep["eval"]["goals"], key=lambda g: g["when"]["at_tick"])  # goals aren't in query order
        gold = [base + timedelta(seconds=g["when"]["at_tick"] / 10) for g in goals]
        tol = [g["when"]["tolerance_ticks"] / 10 for g in goals]
        tasks.append({"seed": ep["meta"]["seed"], "prompt": PROMPT.format(now=base.strftime(FMT), query=ep["query"]),
                      "gold": gold, "tol": tol})
    return tasks


def score(text: str, task: dict) -> float:
    m = re.search(r"\[.*?\]", text, re.S)
    try:
        pred = sorted(datetime.strptime(s.strip(), FMT) for s in json.loads(m.group(0)))
    except Exception:
        return 0.0
    gold = task["gold"]
    s = sum(math.exp(-max(0.0, abs((p - g).total_seconds()) - t) / 120) for p, g, t in zip(pred, gold, task["tol"]))
    return s / max(len(pred), len(gold))  # extra or missing items cost credit


def chat(tok, prompt: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)


def evaluate(model, tok, tasks: list[dict]) -> dict:
    greedy = make_sampler(temp=0.0)
    rs = [score(generate(model, tok, chat(tok, t["prompt"]), max_tokens=160, sampler=greedy), t) for t in tasks]
    return {"mean_reward": sum(rs) / len(rs), "exact": sum(r >= 0.999 for r in rs) / len(rs)}


def seq_logp(model, ids: list[int], plen: int) -> mx.array:
    x = mx.array(ids)[None]
    logits = model(x[:, :-1]).astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tok_lp = mx.take_along_axis(lp, x[:, 1:, None], axis=-1)[0, :, 0]
    return tok_lp[plen - 1:].mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--prompts-per-step", type=int, default=2)
    ap.add_argument("--group", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--n-eval", type=int, default=50)
    args = ap.parse_args()
    random.seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(args.episodes)
    train, held = tasks[:-args.n_eval], tasks[-args.n_eval:]
    model, tok = load(args.model)
    model.freeze()
    linear_to_lora_layers(model, 16, {"rank": args.rank, "scale": 20.0, "dropout": 0.0})
    opt = optim.Adam(learning_rate=args.lr)
    sampler = make_sampler(temp=args.temp)

    def loss_fn(model, seqs, plens, advs):
        return sum(-a * seq_logp(model, s, p) for s, p, a in zip(seqs, plens, advs)) / len(seqs)

    grad_fn = nn.value_and_grad(model, loss_fn)
    log = open(out / "metrics.jsonl", "w")
    before = evaluate(model, tok, held)
    print("before", before, flush=True)
    log.write(json.dumps({"step": 0, "eval": before}) + "\n")

    for step in range(1, args.steps + 1):
        t0 = time.time()
        seqs, plens, advs, rewards = [], [], [], []
        for task in random.sample(train, args.prompts_per_step):
            p_ids = tok.encode(chat(tok, task["prompt"]), add_special_tokens=False)
            outs = [generate(model, tok, p_ids, max_tokens=160, sampler=sampler) for _ in range(args.group)]
            rs = [score(o, task) for o in outs]
            rewards += rs
            mu = sum(rs) / len(rs)
            sd = (sum((r - mu) ** 2 for r in rs) / len(rs)) ** 0.5
            if sd < 1e-6:  # all tied: no learning signal from this group
                continue
            for o, r in zip(outs, rs):
                seqs.append(p_ids + tok.encode(o, add_special_tokens=False) + [tok.eos_token_id])
                plens.append(len(p_ids))
                advs.append((r - mu) / sd)
        loss = 0.0
        if seqs:
            loss, grads = grad_fn(model, seqs, plens, advs)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
            loss = loss.item()
        rec = {"step": step, "reward": sum(rewards) / len(rewards), "loss": loss,
               "used_groups": len(seqs) // args.group, "secs": round(time.time() - t0, 1)}
        print(rec, flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    after = evaluate(model, tok, held)
    print("after", after, flush=True)
    log.write(json.dumps({"step": args.steps, "eval": after}) + "\n")
    mx.save_safetensors(str(out / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))


if __name__ == "__main__":
    main()
