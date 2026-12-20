#!/usr/bin/env bash
# fv-1080ti-layer-1220: droopy GTX 1080 Ti per-layer cost (fit-viz lane/fv-1080ti-layer-1220, forecast frozen)
set -u
D=~/q4suite/fv-1080ti-layer-1220; mkdir -p $D/out; cd $D
LB=~/apps/llama-4c73-sm61/llama-bench
B=/usr/share/ollama/.ollama/models/blobs
ORN=/mnt/datadrive1/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf
export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,memory.used,temperature.gpu,utilization.gpu --format=csv,noheader -lms 1000 > out/smi.csv &
SMI=$!
NUMA="numactl --cpunodebind=1 --membind=0,1"
echo "start $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" > out/card.txt
# dense line, whole on the card
for a in "qwen25-3b-q4km $B/sha256-5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6" "qwen25-7b-q4km $B/sha256-2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730" "qwen25-14b-q4km $B/sha256-2049f5674b1e92b4464e5729975c9689fcfbf0b0e4443ccf10b5339f370f9a54"; do
  set -- $a
  echo "$1 start $(date -u +%FT%TZ)" >> out/card.txt
  $NUMA $LB -m $2 -ngl 99 -fa 1 -t 4 -p 512 -n 128 -r 3 -o jsonl > out/b-$1.jsonl 2> out/b-$1.err
  echo "$1 rc=$? end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" >> out/card.txt
done
# Ornith -ngl sweep: the last N-1 blocks + the output layer on the card, the rest on 4 CPU threads
cat $ORN > /dev/null
for N in 10 17 19 21; do
  echo "orn35-ngl$N start $(date -u +%FT%TZ)" >> out/card.txt
  $NUMA $LB -m $ORN -ngl $N -fa 1 -t 4 -p 512 -n 128 -r 3 -o jsonl > out/b-orn35-ngl$N.jsonl 2> out/b-orn35-ngl$N.err
  echo "orn35-ngl$N rc=$? end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" >> out/card.txt
done
kill $SMI
echo "done $(date -u +%FT%TZ)" >> out/card.txt
