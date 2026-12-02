"""Multi-turn LoRA training, loss on all post-task assistant turns, weighted by 'adv' (SFT: adv=1; RL: group advantage).
usage: train_seq.py data.jsonl out_dir epochs lr [base_model] [init_adapter]"""
import json, os, random, sys, math, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel

data_path, out_dir, epochs, LR = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
base = sys.argv[5] if len(sys.argv) > 5 else "Qwen/Qwen3-1.7B"
init = sys.argv[6] if len(sys.argv) > 6 else None
MAXLEN, ACC = 14000, int(os.getenv("ACC", "4"))
NEG = float(os.getenv("NEG_SCALE", "1.0"))  # <1 damps negative-advantage updates (collapse guard)
MARK = "This is your actual task"
SEED = int(os.getenv("SEED", "0"))
MAX_STEPS = int(os.getenv("MAX_STEPS", "0"))
random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
tok = AutoTokenizer.from_pretrained(base)
THINK = "<think>\n\n</think>\n\n"

def encode(row):
    msgs = row["messages"] + [{"role": "assistant", "content": row["response"]}]
    task_idx = next(i for i, m in enumerate(msgs) if m["role"] == "user" and MARK in m["content"])
    ids, mask = [], []
    for i, m in enumerate(msgs):
        train_turn = m["role"] == "assistant" and i > task_idx
        head = f"<|im_start|>{m['role']}\n" + (THINK if train_turn else "")
        h = tok(head, add_special_tokens=False).input_ids
        b = tok(m["content"] + "<|im_end|>", add_special_tokens=False).input_ids
        t = tok("\n", add_special_tokens=False).input_ids
        ids += h + b + t; mask += [0] * len(h) + [1 if train_turn else 0] * len(b) + [0] * len(t)
    return ids, mask

model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
model.config.use_cache = False
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
if init:
    model = PeftModel.from_pretrained(model, init, is_trainable=True)
else:
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
rows = [json.loads(l) for l in open(data_path)]
data = []
for r in rows:
    ids, mask = encode(r)
    if len(ids) <= MAXLEN and sum(mask) > 0: data.append((ids, mask, float(r.get("adv", 1.0))))
if not data: raise ValueError("No usable training sequences")
print(f"sequences={len(data)}/{len(rows)} max_len={max(len(d[0]) for d in data)}", flush=True)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
inner = model.base_model.model
total = epochs * math.ceil(len(data) / ACC)
if MAX_STEPS: total = min(total, MAX_STEPS)
step = 0; model.train(); run = []
wb = None
if os.getenv("WANDB_MODE", "disabled") != "disabled":
    import wandb
    wb = wandb.init(project=os.getenv("WANDB_PROJECT", "simuhome-rl"),
        name=os.getenv("WANDB_NAME", Path(out_dir).name), job_type="sft",
        config=dict(base_model=base, data=Path(data_path).name, epochs=epochs, lr=LR,
                    accumulation=ACC, seed=SEED, max_length=MAXLEN, max_steps=MAX_STEPS,
                    lr_decay=os.getenv("LR_DECAY", "1"), sequences=len(data), lora_rank=32, lora_alpha=64))
    wb.define_metric("train/*", step_metric="optimizer_step")
for ep in range(epochs):
    random.Random(SEED + ep).shuffle(data)
    for i, (ids, mask, adv) in enumerate(data):
        x = torch.tensor([ids], device="cuda"); m = torch.tensor(mask, device="cuda").bool()
        h = inner.model(input_ids=x).last_hidden_state[0, :-1][m[1:]]
        tgt = x[0, 1:][m[1:]]
        logp = -torch.nn.functional.cross_entropy(inner.lm_head(h).float(), tgt, reduction="none")
        loss = -(adv if adv > 0 else NEG * adv) * logp.mean()
        group_size = min(ACC, len(data) - (i // ACC) * ACC)
        (loss / group_size).backward(); run.append(-logp.mean().item())
        if (i + 1) % ACC == 0 or i == len(data) - 1:
            for g in opt.param_groups: g["lr"] = LR * (max(0.1, 1 - step / total) if os.getenv("LR_DECAY", "1") == "1" else 1.0)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
            nll = sum(run) / len(run)
            if wb: wb.log({"optimizer_step":step, "train/nll":nll, "train/lr":opt.param_groups[0]["lr"],
                "train/grad_norm":float(grad_norm), "train/epoch":ep+(i+1)/len(data),
                "train/peak_gpu_gib":torch.cuda.max_memory_allocated()/2**30})
            if step % 5 == 0 or step == total: print(f"ep{ep} step{step}/{total} nll={nll:.4f}", flush=True)
            run = []
            if MAX_STEPS and step >= MAX_STEPS: break
    if MAX_STEPS and step >= MAX_STEPS: break
model.save_pretrained(out_dir)
if os.getenv("SAVE_MERGED", "1") == "1":
    merged = model.merge_and_unload(); merged.config.use_cache = True
    merged.save_pretrained(out_dir + "_merged"); tok.save_pretrained(out_dir + "_merged")
if wb:
    wb.summary["optimizer_steps"] = step
    wb.finish()
print("saved", out_dir)
