"""Multi-turn LoRA training, loss on all post-task assistant turns, weighted by 'adv' (SFT: adv=1; RL: group advantage).
usage: train_seq.py data.jsonl out_dir epochs lr [base_model] [init_adapter]"""
import json, os, random, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel

data_path, out_dir, epochs, LR = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
base = sys.argv[5] if len(sys.argv) > 5 else "Qwen/Qwen3-1.7B"
init = sys.argv[6] if len(sys.argv) > 6 else None
MAXLEN, ACC = 14000, int(os.getenv("ACC", "4"))
NEG = float(os.getenv("NEG_SCALE", "1.0"))  # <1 damps negative-advantage updates (collapse guard)
MARK = "This is your actual task"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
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
print(f"sequences={len(data)}/{len(rows)} max_len={max(len(d[0]) for d in data)}", flush=True)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
inner = model.base_model.model
total = max(1, epochs * len(data) // ACC); step = 0; model.train(); run = []
for ep in range(epochs):
    random.seed(ep); random.shuffle(data)
    for i, (ids, mask, adv) in enumerate(data):
        x = torch.tensor([ids], device="cuda"); m = torch.tensor(mask, device="cuda").bool()
        h = inner.model(input_ids=x).last_hidden_state[0, :-1][m[1:]]
        tgt = x[0, 1:][m[1:]]
        logp = -torch.nn.functional.cross_entropy(inner.lm_head(h).float(), tgt, reduction="none")
        loss = -(adv if adv > 0 else NEG * adv) * logp.mean()
        (loss / ACC).backward(); run.append(-logp.mean().item())
        if (i + 1) % ACC == 0 or i == len(data) - 1:
            for g in opt.param_groups: g["lr"] = LR * (max(0.1, 1 - step / total) if os.getenv("LR_DECAY", "1") == "1" else 1.0)
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
            if step % 5 == 0: print(f"ep{ep} step{step}/{total} nll={sum(run)/len(run):.4f}", flush=True); run = []
model.save_pretrained(out_dir)
merged = model.merge_and_unload(); merged.save_pretrained(out_dir + "_merged"); tok.save_pretrained(out_dir + "_merged")
print("saved", out_dir)
