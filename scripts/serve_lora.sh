#!/bin/bash
# usage: serve_lora.sh <base_model_path> <base_name> <lora_name> <lora_path|-> <port> <mem>
export PATH=$HOME/vllm-env/.venv/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0
cd ~/vllm-env
LORA=""; [ "$4" != "-" ] && LORA="--enable-lora --max-lora-rank 32 --lora-modules $3=$4"
nohup vllm serve "$1" --served-model-name "$2" --port $5 --max-model-len 16384 --gpu-memory-utilization $6 --enable-prefix-caching --default-chat-template-kwargs "{\"enable_thinking\": false}" $LORA > ~/logs/vllm_$2.log 2>&1 < /dev/null &
for i in $(seq 1 150); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:$5/v1/models | grep -q 200 && { echo "ready $2/$3 :$5"; exit 0; }; sleep 5; done
echo "NOT READY"; tail -5 ~/logs/vllm_$2.log; exit 1
