"""Split SFT examples into train/valid (~10% of trajectories held out) and fit each example
into --max-tokens, the most that fits in 16 GB unified memory on the Mac.

mlx_lm truncates the end of long sequences, which would cut off the trained assistant turn.
So instead we shorten OLD observations (user turns starting with "observation:", oldest first,
except the last KEEP_OBS) to their first OBS_CHARS characters until the example fits. The system
prompt, one-shot demo, task message, recent observations and final assistant turn stay intact.
Examples that still don't fit are dropped.

  python prep_sft.py all.jsonl data/ --max-tokens 7168
"""
import json
import sys
import zlib
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

OBS_PREFIX, KEEP_OBS, OBS_CHARS = "observation:", 2, 300


def fit(msgs: list[dict], n_tokens, cap: int) -> list[dict] | None:
    """Shorten old observations until n_tokens(msgs) <= cap; None if impossible."""
    msgs = [dict(m) for m in msgs]
    old = [i for i, m in enumerate(msgs) if m["role"] == "user" and m["content"].startswith(OBS_PREFIX)][:-KEEP_OBS]
    for i in [None, *old]:
        if i is not None and len(msgs[i]["content"]) > OBS_CHARS:
            msgs[i]["content"] = msgs[i]["content"][:OBS_CHARS] + " …[truncated]"
        if n_tokens(msgs) <= cap:
            return msgs
    return None


def main() -> None:
    src, out, cap = sys.argv[1], Path(sys.argv[2]), int(sys.argv[sys.argv.index("--max-tokens") + 1])
    tok = AutoTokenizer.from_pretrained(snapshot_download("mlx-community/Qwen3-4B-Instruct-2507-4bit"))
    n_tokens = lambda msgs: len(tok.encode(tok.apply_chat_template(msgs, tokenize=False)))
    out.mkdir(parents=True, exist_ok=True)
    files = {"train": open(out / "train.jsonl", "w"), "valid": open(out / "valid.jsonl", "w")}
    kept, dropped, shortened = {"train": 0, "valid": 0}, 0, 0
    for line in open(src):
        msgs = json.loads(line)["messages"]
        fitted = fit(msgs, n_tokens, cap)
        if fitted is None:
            dropped += 1
            continue
        shortened += fitted != msgs
        task = next(m["content"] for m in reversed(msgs) if "User Query:" in m["content"])
        split = "valid" if zlib.crc32(task.encode()) % 10 == 0 else "train"
        files[split].write(json.dumps({"messages": fitted}, ensure_ascii=False) + "\n")
        kept[split] += 1
    print(f"cap={cap} kept={kept} shortened={shortened} dropped={dropped}")


if __name__ == "__main__":
    main()
