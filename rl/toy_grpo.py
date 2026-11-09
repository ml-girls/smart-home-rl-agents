"""Single-turn GRPO sanity check on SimuHome's core scheduling skill (TA: "fine-tune in a
simpler setting first"). Runs on Apple Silicon with MLX + LoRA.

Task: given the current time and a QT4-1 request, output the absolute start time of each
requested action (chronological). Gold = episode goals' base_time + at_tick / 10 s, sorted;
predictions are sorted too, so only the set of times matters, not the listing order.
Reward per goal: exp(-max(0, |err| - tol) / 120 s), averaged; 0 if output isn't a JSON list.

GRPO here = one on-policy gradient step per batch, so the PPO ratio is 1 and clipping is a
no-op; advantages are group-normalised rewards; optional per-token KL to the base policy
(--beta, k3 estimator; base = LoRA scale 0).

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
from mlx.utils import tree_flatten, tree_map
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.lora import LoRALinear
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


def tok_logp(model, ids: list[int], plen: int) -> mx.array:
    x = mx.array(ids)[None]
    logits = model(x[:, :-1]).astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return mx.take_along_axis(lp, x[:, 1:, None], axis=-1)[0, plen - 1:, 0]


def set_lora_scale(model, scale: float) -> None:
    for _, m in model.named_modules():
        if isinstance(m, LoRALinear):
            m.scale = scale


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
    ap.add_argument("--mem-gb", type=int, default=9, help="MLX memory cap")
    ap.add_argument("--beta", type=float, default=0.0, help="KL(policy || base) weight, k3 estimator")
    ap.add_argument("--eval-every", type=int, default=0, help="held-out eval every N steps; keeps best adapter")
    args = ap.parse_args()
    random.seed(0)
    # A 12-sequence backward pass on a 16 GB Mac froze the OS (watchdog kernel panic, 2026-11-07).
    # Cap MLX memory so it fails/waits instead, and accumulate grads one sequence at a time below.
    mx.set_memory_limit(args.mem_gb << 30)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(args.episodes)
    train, held = tasks[:-args.n_eval], tasks[-args.n_eval:]
    model, tok = load(args.model)
    model.freeze()
    linear_to_lora_layers(model, 16, {"rank": args.rank, "scale": 20.0, "dropout": 0.0})
    opt = optim.Adam(learning_rate=args.lr)
    sampler = make_sampler(temp=args.temp)

    def loss_fn(model, s, p, a, ref):
        lp = tok_logp(model, s, p)
        d = ref - lp  # k3 KL estimator per token (GRPO paper): exp(d) - d - 1 >= 0
        return -a * lp.mean() + args.beta * (mx.exp(d) - d - 1).mean()

    grad_fn = nn.value_and_grad(model, loss_fn)
    log = open(out / "metrics.jsonl", "w")
    save = lambda name: mx.save_safetensors(str(out / name), dict(tree_flatten(model.trainable_parameters())))
    before = evaluate(model, tok, held)
    best = before["mean_reward"]
    print("before", before, flush=True)
    log.write(json.dumps({"step": 0, "eval": before}) + "\n")

    for step in range(1, args.steps + 1):
        t0 = time.time()
        seqs, plens, advs, rewards, sample = [], [], [], [], ""
        for task in random.sample(train, args.prompts_per_step):
            p_ids = tok.encode(chat(tok, task["prompt"]), add_special_tokens=False)
            outs = [generate(model, tok, p_ids, max_tokens=160, sampler=sampler) for _ in range(args.group)]
            rs = [score(o, task) for o in outs]
            rewards += rs
            sample = sample or outs[0][:120]
            mu = sum(rs) / len(rs)
            sd = (sum((r - mu) ** 2 for r in rs) / len(rs)) ** 0.5
            if sd < 1e-6:  # all tied: no learning signal from this group
                continue
            for o, r in zip(outs, rs):
                seqs.append(p_ids + tok.encode(o, add_special_tokens=False) + [tok.eos_token_id])
                plens.append(len(p_ids))
                advs.append((r - mu) / sd)
        loss = 0.0
        if seqs:  # same gradient as one batched call, but peak memory of a single sequence
            refs = []
            if args.beta:
                set_lora_scale(model, 0.0)  # LoRA off = frozen base policy
                refs = [mx.stop_gradient(tok_logp(model, s, p)) for s, p in zip(seqs, plens)]
                mx.eval(refs)
                set_lora_scale(model, 20.0)
            acc = None
            for i, (s, p, a) in enumerate(zip(seqs, plens, advs)):
                l, g = grad_fn(model, s, p, a, refs[i] if refs else mx.array(0.0))
                acc = g if acc is None else tree_map(mx.add, acc, g)
                mx.eval(l, acc)
                loss += l.item() / len(seqs)
            opt.update(model, tree_map(lambda x: x / len(seqs), acc))
            mx.eval(model.parameters(), opt.state)
        rec = {"step": step, "reward": sum(rewards) / len(rewards), "loss": loss,
               "used_groups": len(seqs) // args.group, "secs": round(time.time() - t0, 1), "sample": sample}
        print(rec, flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if args.eval_every and step % args.eval_every == 0 and step < args.steps:
            ev = evaluate(model, tok, held)
            print("eval", step, ev, flush=True)
            log.write(json.dumps({"step": step, "eval": ev}) + "\n")
            if ev["mean_reward"] > best:
                best = ev["mean_reward"]
                save("adapters_best.safetensors")

    after = evaluate(model, tok, held)
    print("after", after, flush=True)
    log.write(json.dumps({"step": args.steps, "eval": after}) + "\n")
    save("adapters.safetensors")
    if after["mean_reward"] > best:
        save("adapters_best.safetensors")


if __name__ == "__main__":
    main()
