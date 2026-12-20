#!/bin/bash
# fv-mi50-line-1220: droopy MI50 llama.cpp decode line (fit-viz lane/fv-mi50-line-1220), one llama-bench tg128 per arm,
# every layer on the card, llama.cpp 3a4d304 Vulkan RADV (vk3a) and HIP gfx906 in docker (hip3a), the mi50-climb-1220 builds.
# Kit grown from lab notes (cap, idle check, 1 s thermal watch, docker form);
# the bench driver is fit-viz tools/bench_gpu.sh (its JSON lines feed tools/record_bench.py gpu).
# Run on droopy as a system transient unit so the card's render node is reachable (the login account is not in render):
#   sudo systemd-run --unit=fvmi50line --collect -p User=$USER -p SupplementaryGroups=render -p AllowedCPUs=10-19,30-39 \
#     -p Nice=-10 --setenv=HOME=$HOME bash ~/q4suite/fv-mi50-line-1220/run.sh
set -uo pipefail
K=$HOME/q4suite/fv-mi50-line-1220; O=$K/out; mkdir -p $O
D=/sys/bus/pci/devices/0000:9b:00.0; h=$(echo $D/hwmon/hwmon*)
MD=/mnt/nvme-p4/models/fv-mi50-line-1220
IMG=mixa3607/rocm-gfx906:10.1-complete; CAP_W=${CAP_W:-110}; HOME_CAP=100
export GEN=128 REPS=${REPS:-5}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $O/card.txt; }
setcap() { echo $(( $1*1000000 )) | sudo -n tee $h/power1_cap >/dev/null; log "cap set $1 W, reads $(( $(cat $h/power1_cap)/1000000 )) W"; }
sample() { echo "$(date +%s) $(( $(cat $h/power1_input)/1000000 )) $(( $(cat $h/temp2_input)/1000 )) $(( $(cat $h/temp3_input)/1000 )) $(cat $D/gpu_busy_percent) $(( $(cat $h/temp1_input)/1000 )) $(( $(cat $D/mem_info_vram_used)/1048576 )) $(grep '\*' $D/pp_dpm_sclk | awk '{print $2}') $(grep '\*' $D/pp_dpm_mclk | awk '{print $2}')"; }
# watch TAG PID [CONTAINER]: 1 s samples (epoch W junction mem busy edge vram_MiB sclk mclk) until PID ends; kill on a thermal limit
watch() { local tag=$1 pid=$2 ct=${3:-}; : > $O/t-$tag.tsv
  while kill -0 $pid 2>/dev/null; do local s; s=$(sample); echo "$s" >> $O/t-$tag.tsv; set -- $s
    if [ $6 -ge 95 ] || [ $3 -ge 110 ] || [ $4 -ge 94 ]; then log "$tag THERMAL edge $6 junction $3 mem $4: killed"; echo "$tag" >> $O/thermal.txt
      [ -n "$ct" ] && docker kill $ct >/dev/null 2>&1; kill $pid 2>/dev/null; fi; sleep 1; done; }
peak() { awk '{if($2>p)p=$2; if($3>j)j=$3; if($4>m)m=$4; if($6>e)e=$6} END{print "peak W",p,"junction",j,"mem",m,"edge",e}' $O/t-$1.tsv; }
coolto() { for i in $(seq 1 90); do [ $(cat $h/temp2_input) -le $1 ] && break; sleep 5; done; log "cool junction $(( $(cat $h/temp2_input)/1000 ))"; }
VK=$HOME/apps/llama-vk-3a4d304 HIP=$HOME/apps/llama-hip-3a4d304-gfx906
run() { local e=$1 arm=$2 kind=$3 f=$4 tag=$1-$2; coolto 65000
  printf '%s\t%s\t%s\n' "$arm" "$kind" "$MD/$f" > $O/arms-$tag.tsv
  log "$tag start load $(cut -d' ' -f1-3 /proc/loadavg)"
  case $e in
    vk) ( cd $VK && LD_LIBRARY_PATH=$VK VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
          bash $K/bench_gpu.sh $O/arms-$tag.tsv numactl --cpunodebind=1 --membind=0,1 ./llama-bench -fa 1 -t 4 > $O/b-$tag.jsonl ) & ;;
    hip) ( bash $K/bench_gpu.sh $O/arms-$tag.tsv docker run --rm --name fvmi50-$tag --network host --device /dev/kfd --device /dev/dri \
          --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) --cpuset-cpus 10-19,30-39 --cpuset-mems 0,1 \
          --security-opt seccomp=unconfined --ipc host -v $MD:$MD:ro -v $HIP:$HIP:ro -e LD_LIBRARY_PATH=$HIP -e HIP_VISIBLE_DEVICES=0 -w $HIP $IMG \
          ./llama-bench -fa 1 -t 4 > $O/b-$tag.jsonl ) & ;;
  esac
  local R=$!; watch $tag $R fvmi50-$tag; wait $R; log "$tag exit $? $(peak $tag); $(cut -c1-160 $O/b-$tag.jsonl)"; }
# idle check: busy 0 for 30 s, then the cap
for i in $(seq 1 60); do b=$(cat $D/gpu_busy_percent); [ "$b" = 0 ] && ok=$((${ok:-0}+1)) || ok=0; [ ${ok} -ge 6 ] && break; sleep 5; done
[ ${ok:-0} -ge 6 ] || { log "card never idle 30 s: nothing run"; exit 5; }
trap 'setcap $HOME_CAP; log "end; cap restored"' EXIT
log "start; cap at start $(( $(cat $h/power1_cap)/1000000 )) W; vbios $(cat $D/vbios_version) link $(cat $D/current_link_speed) x$(cat $D/current_link_width)"
setcap $CAP_W
for e in vk hip; do
  run $e qwen25-3b-q4km dense qwen25-3b-q4km.gguf
  run $e qwen25-7b-q4km dense qwen25-7b-q4km.gguf
  run $e qwen25-14b-q4km dense qwen25-14b-q4km.gguf
  run $e orn35-q2kl moe Ornith-1.5-35B-A3B-Q2_K_L.gguf
done
