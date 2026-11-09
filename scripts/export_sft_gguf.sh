#!/usr/bin/env bash
# Export the MLX LoRA SFT adapter to an Ollama model with the same serving setup as the baselines.
#   scripts/export_sft_gguf.sh <adapter_dir> <out_dir> <llama.cpp checkout>
# Needs: mlx_lm, llama.cpp (brew install llama.cpp for llama-quantize; a git checkout for
# convert_hf_to_gguf.py + gguf-py with its requirements). Peak disk ~18 GB; intermediates are deleted.
# Why not `ollama create -q q4_K_M` from safetensors: Ollama 0.40 only offers int4/int8/fp4 there.
# Why the template patch: the adapter emits an empty <think></think> before its JSON, and Ollama 0.40
# renders with the GGUF-embedded chat template (Modelfile TEMPLATE is ignored), routing the reply into
# `reasoning` -> empty content. Prefilling the empty think block in the generation prompt fixes it.
set -euo pipefail
ADAPTER=$1; OUT=$2; LCPP=$3
HERE="$(cd "$(dirname "$0")/.." && pwd)"
python -m mlx_lm fuse --model mlx-community/Qwen3-4B-Instruct-2507-4bit --adapter-path "$ADAPTER" \
  --save-path "$OUT/fused_bf16" --dequantize
# mlx saves extra_special_tokens as a list; transformers' converter expects a dict.
python - "$OUT/fused_bf16/tokenizer_config.json" <<'PY'
import json, sys; p = sys.argv[1]; d = json.load(open(p)); d.pop("extra_special_tokens", None); json.dump(d, open(p, "w"), indent=2)
PY
python "$LCPP/convert_hf_to_gguf.py" "$OUT/fused_bf16" --outtype bf16 --outfile "$OUT/sft_bf16.gguf"
rm -rf "$OUT/fused_bf16"
llama-quantize "$OUT/sft_bf16.gguf" "$OUT/sft_q4.gguf" Q4_K_M
rm -f "$OUT/sft_bf16.gguf"
python "$LCPP/gguf-py/gguf/scripts/gguf_new_metadata.py" "$OUT/sft_q4.gguf" "$OUT/sft_qwen3-4b_q4_K_M.gguf" \
  --chat-template "$(cat "$HERE/configs/ollama/chat_template_qwen3-4b-sft.jinja")" --force
rm -f "$OUT/sft_q4.gguf"
cp "$HERE/configs/ollama/Modelfile.qwen3-4b-sft-16k" "$OUT/"
(cd "$OUT" && ollama create qwen3-4b-sft-16k -f Modelfile.qwen3-4b-sft-16k)
