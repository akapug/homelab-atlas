#!/usr/bin/env bash
# synthetic llama-server launch: every layer on the GPU, the card's full sampler pinned on the server
S='{"temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0}'
"$B" -m /models/m.gguf -ngl 99 -c 32768 --top-k 0 --min-p 0 --temp 1.0 --top-p 0.95 --host 127.0.0.1 --port 8099 --log-file server.log
python3 -I model-screen.py ask --extra-body "$S"
