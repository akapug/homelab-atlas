#!/bin/bash
# fv-split-score-1220: score the frozen forecast fv-1080ti-layer-1220-droopy-split (predictions ledger) on droopy:
# Ornith-1.5-35B-A3B Q4_K_M whole on the GTX 1080 Ti (CUDA0, main) + the MI50 (Vulkan0, RADV), llama.cpp 3a4d304 built with
# CUDA sm_61 + Vulkan in one build (~/apps/llama-cuvk-3a4d304-sm61), -sm layer at -ts 4/16 and 9/13, tg128 x 3 after warm-up.
# Kit: data/bench-raw/fv-mi50-line-1220/run.sh (cap, idle check, 1 s thermal watch); driver tools/bench_gpu.sh (its JSON lines
# feed tools/record_bench.py gpu). The MI50 is capped to CAP_W (110) for the run and set back to 100 W after, read back.
# Run on droopy as a system transient unit so the MI50 render node is reachable (the login account is not in render):
#   sudo systemd-run --unit=fvsplit --collect -p User=$USER -p SupplementaryGroups=render -p AllowedCPUs=10-19,30-39 \
#     -p Nice=-10 --setenv=HOME=$HOME bash ~/q4suite/fv-split-score-1220/run.sh
set -uo pipefail
K=$HOME/q4suite/fv-split-score-1220; O=$K/out; mkdir -p $O
D=/sys/bus/pci/devices/0000:9b:00.0; h=$(echo $D/hwmon/hwmon*)
MF=/mnt/nvme-p4/models/fv-split-score-1220/Ornith-1.5-35B-Q4_K_M.gguf
APP=$HOME/apps/llama-cuvk-3a4d304-sm61; CAP_W=${CAP_W:-110}; HOME_CAP=100
export GEN=128 REPS=${REPS:-3}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $O/card.txt; }
setcap() { echo $(( $1*1000000 )) | sudo -n tee $h/power1_cap >/dev/null; log "cap set $1 W, reads $(( $(cat $h/power1_cap)/1000000 )) W"; }
sample() { echo "$(date +%s) $(( $(cat $h/power1_input)/1000000 )) $(( $(cat $h/temp2_input)/1000 )) $(( $(cat $h/temp3_input)/1000 )) $(cat $D/gpu_busy_percent) $(( $(cat $h/temp1_input)/1000 )) $(( $(cat $D/mem_info_vram_used)/1048576 )) $(nvidia-smi --query-gpu=power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')"; }
# watch TAG PID: 1 s samples (epoch mi50_W junction mem busy edge vram_MiB 1080ti:W,temp,util,MiB) until PID ends; kill on a thermal limit
watch() { local tag=$1 pid=$2; : > $O/t-$tag.tsv
  while kill -0 $pid 2>/dev/null; do local s; s=$(sample); echo "$s" >> $O/t-$tag.tsv; set -- $s
    if [ $6 -ge 95 ] || [ $3 -ge 110 ] || [ $4 -ge 94 ]; then log "$tag THERMAL edge $6 junction $3 mem $4: killed"; echo "$tag" >> $O/thermal.txt; pkill -P $pid; kill $pid 2>/dev/null; fi; sleep 1; done; }
peak() { awk '{if($2>p)p=$2; if($3>j)j=$3; if($4>m)m=$4; if($6>e)e=$6; split($8,n,","); if(n[1]>q)q=n[1]; if(n[2]>t)t=n[2]} END{print "mi50 peak W",p,"junction",j,"mem",m,"edge",e,"; 1080ti peak W",q,"temp",t}' $O/t-$1.tsv; }
coolto() { for i in $(seq 1 90); do [ $(cat $h/temp2_input) -le $1 ] && break; sleep 5; done; log "cool junction $(( $(cat $h/temp2_input)/1000 ))"; }
run() { local ts=$1 tag=ts${1/\//-}; coolto 65000
  printf 'orn35-q4km-ts%s\tmoe\t%s\n' "${ts/\//-}" "$MF" > $O/arms-$tag.tsv
  log "$tag start load $(cut -d' ' -f1-3 /proc/loadavg)"
  ( cd $APP && LD_LIBRARY_PATH=$APP VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
      bash $K/bench_gpu.sh $O/arms-$tag.tsv numactl --cpunodebind=1 --membind=0,1 ./llama-bench -fa 1 -t 4 -sm layer -ts $ts -dev CUDA0/Vulkan0 > $O/b-$tag.jsonl 2> $O/b-$tag.err ) &
  local R=$!; watch $tag $R; wait $R; log "$tag exit $? $(peak $tag); $(cut -c1-200 $O/b-$tag.jsonl)"; }
for i in $(seq 1 60); do b=$(cat $D/gpu_busy_percent); [ "$b" = 0 ] && ok=$((${ok:-0}+1)) || ok=0; [ ${ok} -ge 6 ] && break; sleep 5; done
[ ${ok:-0} -ge 6 ] || { log "MI50 never idle 30 s: nothing run"; exit 5; }
restore() { if command -v rocm-smi >/dev/null; then sudo -n rocm-smi --setpoweroverdrive $HOME_CAP --autorespond yes >/dev/null 2>&1 || echo $(( HOME_CAP*1000000 )) | sudo -n tee $h/power1_cap >/dev/null; else echo $(( HOME_CAP*1000000 )) | sudo -n tee $h/power1_cap >/dev/null; fi
  log "end; cap restored, reads $(( $(cat $h/power1_cap)/1000000 )) W"; }
trap restore EXIT
log "start; MI50 cap at start $(( $(cat $h/power1_cap)/1000000 )) W; vbios $(cat $D/vbios_version) link $(cat $D/current_link_speed) x$(cat $D/current_link_width)"
( cd $APP && LD_LIBRARY_PATH=$APP VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json ./llama-bench --list-devices ) >> $O/card.txt 2>&1
cat $MF > /dev/null
setcap $CAP_W
run 4/16
run 9/13
