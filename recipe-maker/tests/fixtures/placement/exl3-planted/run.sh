#!/bin/bash
docker run --rm --gpus device=0 -e GLM53_MODE=nvme -e GLM53_NV_RAM_GB=107 -e GLM53_FORCE_SAMPLING=temperature=1.0,top_p=0.95,top_k=0,min_p=0 image
