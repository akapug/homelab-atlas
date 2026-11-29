#!/usr/bin/env bash
# synthetic llama-server launch: experts forced to the CPU, the request pins only temperature and top_p
S='{"temperature": 1.0, "top_p": 0.95}'
"$B" -m /models/m.gguf -ngl 99 -ot exps=CPU -t 16 -c 65536 --host 127.0.0.1 --port 8099 --log-file server.log
python3 -I model-screen.py ask --extra-body "$S"
