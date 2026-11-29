#!/usr/bin/env bash
# synthetic XeStrata batch arm: the client pins the full sampler
python3 -I decode-scale-client.py --n 16 --extra-body '{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}'
