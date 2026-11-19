#!/bin/bash
# usage: serve2.sh <model_path_or_hf_name> <served_name> <port> <gpu_mem_fraction>   (does not kill other servers)
export PATH=$HOME/vllm-env/.venv/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0
cd ~/vllm-env
nohup vllm serve "$1" --served-model-name "$2" --port $3 --max-model-len 16384 --gpu-memory-utilization $4 --enable-prefix-caching --default-chat-template-kwargs "{\"enable_thinking\": false}" > ~/logs/vllm_$2.log 2>&1 < /dev/null &
for i in $(seq 1 120); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:$3/v1/models | grep -q 200 && { echo "ready $2 :$3"; exit 0; }; sleep 5; done
echo "NOT READY $2"; tail -5 ~/logs/vllm_$2.log; exit 1
