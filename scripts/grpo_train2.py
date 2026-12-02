"""GRPO update (PPO clip, KL to reference = adapter disabled, token-level loss, per-turn advantages) with recipe switches.
usage: grpo_train2.py data.jsonl out_adapter base_model [init_adapter]
env: LR BETA CLIP_LO CLIP_HI EPOCHS ACC LOG MAXLEN MAX_SEQ  LOSS_NORM=tokens|const (const = Dr.GRPO, divide by NORM_C per sequence)  NORM_C  ENT_COEF"""
import json, os, random, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel

data_path, out_dir, base = sys.argv[1], sys.argv[2], sys.argv[3]
init = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
LR = float(os.getenv("LR", "1e-5")); BETA = float(os.getenv("BETA", "0.02")); CLO = float(os.getenv("CLIP_LO", "0.2")); CHI = float(os.getenv("CLIP_HI", "0.28"))
EPOCHS = int(os.getenv("EPOCHS", "1")); ACC = int(os.getenv("ACC", "8")); LOG = os.getenv("LOG", "results/grpo_train_log.jsonl"); MAXLEN = int(os.getenv("MAXLEN", "14000"))
LOSS_NORM = os.getenv("LOSS_NORM", "tokens"); NORM_C = float(os.getenv("NORM_C", "1000")); ENT = float(os.getenv("ENT_COEF", "0")); CH = 512 if ENT > 0 else 1024
MARK = "This is your actual task"; THINK = "<think>\n\n</think>\n\n"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")

def encode(row):
    msgs = row["messages"] + [{"role": "assistant", "content": row["response"]}]
    task_idx = next(i for i, m in enumerate(msgs) if m["role"] == "user" and MARK in m["content"])
    ids, mask, turn = [], [], []; tj = -1
    for i, m in enumerate(msgs):
        train_turn = m["role"] == "assistant" and i > task_idx
        if train_turn: tj += 1
        h = tok(f"<|im_start|>{m['role']}\n" + (THINK if train_turn else ""), add_special_tokens=False).input_ids
        b = tok(m["content"] + "<|im_end|>", add_special_tokens=False).input_ids; t = tok("\n", add_special_tokens=False).input_ids
        ids += h + b + t; mask += [0] * len(h) + [1 if train_turn else 0] * len(b) + [0] * len(t); turn += [-1] * len(h) + [tj if train_turn else -1] * len(b) + [-1] * len(t)
    return ids, mask, turn

torch.manual_seed(int(os.getenv("SEED", "0")))  # same LoRA init across runs started from the same checkpoint
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
model.config.use_cache = False
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
if init: model = PeftModel.from_pretrained(model, init, is_trainable=True)
else: model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
inner = model.base_model.model
rows = [json.loads(l) for l in open(data_path)]
data = []
for r in rows:
    ids, mask, turn = encode(r)
    if len(ids) > MAXLEN or sum(mask) == 0: continue
    ta = r.get("turn_adv"); adv = [(ta[t] if ta and 0 <= t < len(ta) else r["adv"]) for t, m in zip(turn, mask) if m]
    data.append({"ids": ids, "mask": mask, "adv": torch.tensor(adv, dtype=torch.float32)})
MAXSEQ = int(os.getenv("MAX_SEQ", "120"))
if len(data) > MAXSEQ: data = random.Random(0).sample(data, MAXSEQ)
print("sequences=%d/%d tokens(trained)=%d" % (len(data), len(rows), sum(int(sum(d["mask"])) for d in data)), flush=True)

def token_logps(d, grad, ent=False):
    x = torch.tensor([d["ids"]], device="cuda"); m = torch.tensor(d["mask"], device="cuda").bool()
    with torch.set_grad_enabled(grad):
        h = inner.model(input_ids=x).last_hidden_state[0, :-1][m[1:]]; tgt = x[0, 1:][m[1:]]
        lps, ens = [], []
        for i in range(0, h.shape[0], CH):
            ls = torch.log_softmax(inner.lm_head(h[i:i + CH]).float(), -1); lps.append(ls.gather(-1, tgt[i:i + CH, None])[:, 0])
            if ent: ens.append(-(ls.exp() * ls).sum(-1))
        return (torch.cat(lps), torch.cat(ens)) if ent else torch.cat(lps)

if not data: raise ValueError("No usable GRPO sequences")
wb = None
if os.getenv("WANDB_MODE", "disabled") != "disabled":
    import wandb
    wb = wandb.init(project=os.getenv("WANDB_PROJECT", "simuhome-rl"),
        name=os.getenv("WANDB_NAME") or os.path.basename(out_dir), job_type="grpo",
        config=dict(base_model=base, init_adapter=init, dataset=os.path.basename(data_path),
                    lr=LR, beta=BETA, clip_lo=CLO, clip_hi=CHI, epochs=EPOCHS,
                    accumulation=ACC, loss_norm=LOSS_NORM, entropy_coef=ENT,
                    seed=int(os.getenv("SEED", "0")), sequences=len(data),
                    reward=os.getenv("REWARD", "unspecified")))
    wb.define_metric("train/*", step_metric="optimizer_step")
model.eval(); t0 = time.time()
for d in data:
    d["old"] = token_logps(d, False).cpu()
    with model.disable_adapter(): d["ref"] = token_logps(d, False).cpu()
print("old/ref logps done in %.0fs" % (time.time() - t0), flush=True)
model.train(); params = [p for p in model.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
os.makedirs(os.path.dirname(LOG) or ".", exist_ok=True); step = 0; stop = False; klh = []; KL_STOP = float(os.getenv("KL_STOP", "0"))
for ep in range(EPOCHS):
    random.seed(ep); random.shuffle(data)
    for g0 in range(0, len(data), ACC):
        grp = data[g0:g0 + ACC]; ntok = sum(len(d["old"]) for d in grp); denom = ntok if LOSS_NORM == "tokens" else len(grp) * NORM_C
        st = {"pg": 0.0, "kl": 0.0, "clip": 0.0, "ratio": 0.0, "ent": 0.0}
        for d in grp:
            if ENT > 0: lp, en = token_logps(d, True, True)
            else: lp, en = token_logps(d, True), None
            old = d["old"].cuda(); ref = d["ref"].cuda(); A = d["adv"].cuda()
            ratio = torch.exp(lp - old); clipped = torch.clamp(ratio, 1 - CLO, 1 + CHI)
            pg = -torch.minimum(ratio * A, clipped * A); dk = (ref - lp).clamp(-20.0, 5.0); kl = torch.exp(dk) - dk - 1  # clamp: k3 explodes on rare tokens where the policy fell far below the reference
            tl = pg + BETA * kl - (ENT * en if en is not None else 0.0)
            (tl.sum() / denom).backward()
            st["pg"] += pg.sum().item() / ntok; st["kl"] += kl.sum().item() / ntok; st["clip"] += ((ratio - clipped).abs() > 1e-6).float().sum().item() / ntok
            st["ratio"] += ratio.sum().item() / ntok
            if en is not None: st["ent"] += en.sum().item() / ntok
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
        rec = dict(st, step=step, epoch=ep, seqs=len(grp), tokens=ntok); print(json.dumps(rec), flush=True)
        with open(LOG, "a") as fh: fh.write(json.dumps(dict(rec, data=os.path.basename(data_path))) + "\n")
        if wb is not None:
            metrics = {"optimizer_step":step, "train/policy_loss":st["pg"],
                       "train/kl":st["kl"], "train/clip_fraction":st["clip"],
                       "train/ratio":st["ratio"], "train/grad_norm":float(grad_norm),
                       "train/lr":LR, "train/tokens":ntok, "train/epoch":ep,
                       "train/peak_gpu_gib":torch.cuda.max_memory_allocated()/2**30}
            if ENT > 0: metrics["train/entropy"] = st["ent"]
            wb.log(metrics)
        klh.append(st["kl"])
        if KL_STOP > 0 and len(klh) >= 5 and sorted(klh[-5:])[2] > KL_STOP: print("KL_STOP at step %d (median kl %.4f)" % (step, sorted(klh[-5:])[2]), flush=True); stop = True; break
    if stop: break
model.save_pretrained(out_dir)
if wb is not None:
    wb.summary["optimizer_steps"] = step
    wb.summary["kl_early_stop"] = stop
    wb.finish()
print("saved", out_dir)
