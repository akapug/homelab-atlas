#!/bin/bash
# fv-mi50-line-1220 (MI25 arm): lassie MI25 llama.cpp Vulkan decode line for its per-block term (Savant e0dbd41e3e84), with the
# build the R8 -ts sweep ran (~/apps/llama-cv-7790a92, CUDA + Vulkan; -dev Vulkan0 = the MI25) at the sweep's 110 W cap, restored after.
# Same three Qwen2.5 files as the droopy 1080 Ti and MI50 lines, plus gpt-oss-20b MXFP4 (the MI25 line's MoE row of 10-20).
# Guard as the R8 kit (unpublished): stop at junction >= 108 or HBM >= 98 C. Run as the fab user on lassie: bash run-mi25.sh
set -uo pipefail
K=$HOME/fv-mi50-line-1220; O=$K/out; mkdir -p $O
D=$(readlink -f /sys/class/drm/card1/device); h=$(echo $D/hwmon/hwmon*)
MD=$HOME/models/fv-mi50-line-1220 LL=$HOME/apps/llama-cv-7790a92/bin
CAP_W=${CAP_W:-110}; HOME_CAP=$(( $(cat $h/power1_cap)/1000000 ))
export GEN=128 REPS=${REPS:-5}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $O/card.txt; }
setcap() { echo $(( $1*1000000 )) | sudo -n tee $h/power1_cap >/dev/null; log "cap set $1 W, reads $(( $(cat $h/power1_cap)/1000000 )) W"; }
sample() { echo "$(date +%s) $(( $(cat $h/power1_average 2>/dev/null || cat $h/power1_input)/1000000 )) $(( $(cat $h/temp2_input)/1000 )) $(( $(cat $h/temp3_input)/1000 )) $(cat $D/gpu_busy_percent) $(( $(cat $h/temp1_input)/1000 )) $(( $(cat $D/mem_info_vram_used)/1048576 ))"; }
watch() { local tag=$1 pid=$2; : > $O/t-$tag.tsv
  while kill -0 $pid 2>/dev/null; do local s; s=$(sample); echo "$s" >> $O/t-$tag.tsv; set -- $s
    if [ $3 -ge 108 ] || [ $4 -ge 98 ]; then log "$tag THERMAL junction $3 mem $4: killed"; echo "$tag" >> $O/thermal.txt; pkill -P $pid; kill $pid 2>/dev/null; fi; sleep 1; done; }
peak() { awk '{if($2>p)p=$2; if($3>j)j=$3; if($4>m)m=$4; if($6>e)e=$6} END{print "peak W",p,"junction",j,"mem",m,"edge",e}' $O/t-$1.tsv; }
coolto() { for i in $(seq 1 90); do [ $(cat $h/temp2_input) -le $1 ] && break; sleep 5; done; log "cool junction $(( $(cat $h/temp2_input)/1000 ))"; }
run() { local arm=$1 kind=$2 f=$3 tag=vk-$1; coolto 65000
  printf '%s\t%s\t%s\n' "$arm" "$kind" "$f" > $O/arms-$tag.tsv
  log "$tag start load $(cut -d' ' -f1-3 /proc/loadavg)"
  ( cd $LL && LD_LIBRARY_PATH=$LL bash $K/bench_gpu.sh $O/arms-$tag.tsv nice -n -5 ./llama-bench -dev Vulkan0 -fa 1 -t 4 > $O/b-$tag.jsonl ) & local R=$!
  watch $tag $R; wait $R; log "$tag exit $? $(peak $tag); $(cut -c1-160 $O/b-$tag.jsonl)"; }
for i in $(seq 1 60); do b=$(cat $D/gpu_busy_percent); [ "$b" = 0 ] && ok=$((${ok:-0}+1)) || ok=0; [ ${ok} -ge 6 ] && break; sleep 5; done
[ ${ok:-0} -ge 6 ] || { log "card never idle 30 s: nothing run"; exit 5; }
trap 'setcap $HOME_CAP; log "end; cap restored"' EXIT
log "start; cap at start $HOME_CAP W; vbios $(cat $D/vbios_version) link $(cat $D/current_link_speed) x$(cat $D/current_link_width); devices: $(cd $LL && LD_LIBRARY_PATH=$LL ./llama-bench --list-devices 2>&1 | tr '\n' ' ' | cut -c1-300)"
setcap $CAP_W
run qwen25-3b-q4km dense $MD/qwen25-3b-q4km.gguf
run qwen25-7b-q4km dense $MD/qwen25-7b-q4km.gguf
run qwen25-14b-q4km dense $MD/qwen25-14b-q4km.gguf
run gpt-oss-20b-mxfp4 moe $HOME/models/mi25/gpt-oss-20b-MXFP4.gguf
