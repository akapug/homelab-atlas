#!/usr/bin/env bash
python3 -I client.py --extra-body '{"temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0}'
