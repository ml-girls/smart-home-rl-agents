"""LoRA SFT on assistant responses only. usage: train_sft.py data.jsonl out_dir [epochs] [base_model] [init_adapter]"""
import json, random, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel

data_path, out_dir = sys.argv[1], sys.argv[2]
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 2
base = sys.argv[4] if len(sys.argv) > 4 else "Qwen/Qwen3-1.7B"
init = sys.argv[5] if len(sys.argv) > 5 else None
MAXLEN, LR, ACC = 12000, 1e-4, 8
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
if init:
    model = PeftModel.from_pretrained(model, init, is_trainable=True)
else:
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
rows = [json.loads(l) for l in open(data_path)]
def enc(r):
    p = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pi = tok(p, add_special_tokens=False).input_ids
    ri = tok(r["response"] + "<|im_end|>", add_special_tokens=False).input_ids
    return pi, ri
data = [e for e in map(enc, rows) if len(e[0]) + len(e[1]) <= MAXLEN]
print(f"examples={len(data)}/{len(rows)} max_len={max(len(a)+len(b) for a,b in data)}", flush=True)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
steps_total = epochs * len(data) // ACC; step = 0
inner = model.base_model.model  # Qwen3ForCausalLM
model.train()
for ep in range(epochs):
    random.seed(ep); random.shuffle(data); run = 0.0
    for i, (pi, ri) in enumerate(data):
        ids = torch.tensor([pi + ri], device="cuda")
        h = inner.model(input_ids=ids).last_hidden_state[0, len(pi) - 1 : -1]
        logits = inner.lm_head(h).float()
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor(ri, device="cuda"))
        (loss / ACC).backward(); run += loss.item()
        if (i + 1) % ACC == 0:
            for g in opt.param_groups: g["lr"] = LR * max(0.1, 1 - step / max(steps_total, 1))
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
            if step % 5 == 0: print(f"ep{ep} step{step}/{steps_total} loss={run/ACC/5:.4f}", flush=True); run = 0.0
model.save_pretrained(out_dir)
merged = model.merge_and_unload(); merged.save_pretrained(out_dir + "_merged"); tok.save_pretrained(out_dir + "_merged")
print("saved", out_dir)
