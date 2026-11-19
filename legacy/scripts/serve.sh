#!/bin/bash
# usage: serve.sh <model_path_or_name> <served_name>  -- (re)starts vLLM on :8001 and waits until ready
pkill -f "[b]in/vllm serve"; sleep 10
export PATH=$HOME/vllm-env/.venv/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0
cd ~/vllm-env
nohup vllm serve "$1" --served-model-name "$2" --port 8001 --max-model-len 16384 --gpu-memory-utilization 0.80 --enable-prefix-caching --default-chat-template-kwargs "{\"enable_thinking\": false}" > ~/logs/vllm_$2.log 2>&1 < /dev/null &
for i in $(seq 1 60); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8001/v1/models | grep -q 200 && { echo "ready $2"; exit 0; }; sleep 5; done
echo "NOT READY"; exit 1
