# Qwen4-35B-A3B on a ~$70 AMD Instinct MI25 (16 GB HBM2, gfx900)

A 2017 datacenter card that sells used for well under $100 (we paid about $50 for ours) runs a current 35B
mixture-of-experts model with **every layer and every expert on the card**: 44 tok/s for one agent, 75 tok/s in total
for four agents at a 16K-token shared prompt, and still 35 tok/s for one agent at 64K. No ROCm: upstream llama.cpp on
Vulkan (Mesa RADV). The card runs at 180 W through a soft PowerPlay table instead of its vBIOS's 110 W cap, with no
flash.

All numbers are MEASURED on a test box (a 2017 two-socket server: 2x EPYC 7601, 1 TB DDR4-2400, box D of [the card
page](README.md)) on 2026-12-09, from the raw benchmark files of the runs. Conditions are under each table.

## At a glance

| what | measured |
|---|---|
| model | Qwen4-35B-A3B (35B MoE, 3B active), ISTA-DASLab GSQ-RCO **IQ2_S** GGUF (2.75 bits a weight) |
| on the card | 42 of 42 layers, 11,322 MiB model buffer; only the input lookups (2 graph splits) run on the CPU |
| in host RAM | the 41 GB n-gram table (`per_layer_token_embd`), read row by row through mmap |
| decode, 1 agent | **44.4** tok/s at a 4K prompt, 42.4 at 16K, 35.3 at 32K, 34.55 at 64K |
| prefill (prompt reading) | 580 tok/s at 4K, 546-550 at 8K, 492 at 16K, 411 at 32K, 316 at 64K |
| several agents at a 16K shared prompt | **75.2** tok/s in total for 4, 50.7 for 8 |
| as a server, 4 slots x 49,152 tokens | 4 agents on ~2K-token prompts: **15.9** tok/s each (median), first token 13.2 s (median) |
| power and heat at 180 W | 182 W busy median, 208 W peak; junction 90 C peak, HBM 83 C peak (16K run) |
| VRAM at 4 x 49,152 tokens, f16 KV | 16.49 of 17.16 GB |

## Results

`llama-batched-bench -ngl 99 -fa on -b 2048 -ub 512 -kvu -pps`, f16 KV cache, llama.cpp 3a4d304 Vulkan, MI25 at
180 W. `-pps` reads one prompt that every agent shares, then each agent decodes at that depth. `-t 8` for the 4K, 8K
and 16K rows, `-t 4` for 32K and 64K (the threads only run the input lookups). Decode is 64 tokens an agent at 4K and
16K, 32 at 32K and 64K, 8 at 8K (three runs). The table was computed from the raw outputs with a script, not copied by
hand.

| shared prompt, tokens | prefill tok/s | decode, 1 agent | 4 agents, total | 8 agents, total |
|---:|---:|---:|---:|---:|
| 4,096 | 580 | 44.38 | 80.2 | 62.7 |
| 8,192 (3 runs) | 546-550 | 38.6-39.4 (8 tokens) | not run | not run |
| 16,384 | 492 | **42.39** | **75.2** | 50.7 |
| 32,768 | 411 | 35.28 | not run | not run |
| 65,536 | 316 | 34.55 | not run | not run |

- Eight agents total less than four (50.7 against 75.2 at 16K). We have not found out why; serve four.
- Bytes a decoded token reads, from the GGUF header: 1.83 GB of dense weights plus 8 of 256 experts (0.33 GB), 2.16 GB
  in all. At 44 tok/s that is about 95 GB/s, 20 % of the card's 484 GB/s on paper. A per-op log of a 4-agent step put
  about 50 ms of GPU time inside 76 ms of wall time: graph dispatch and host time, not HBM, set the speed. Our
  reading, from one per-op log.
- We froze a forecast before the first run. 6 of 7 scored metrics landed in its bands; prefill came in at twice the
  forecast (forecast 250, measured 550-585 at 4-8K).

**Through the server** (the unit below, the path an agent takes, `/v1/chat/completions`):

| load | result |
|---|---|
| one coding question, temperature 0 | 44.2 tok/s decode; the answer (an `is_prime` and the 10th prime) was correct |
| 1 agent, ~2,040-token prompts, 256 tokens out | 43.5 tok/s, first token 4.1 s |
| 4 agents at once, same shape, 4 x 49,152-token slots | 15.89 tok/s each (median), 34.7 tok/s wall in total including prompt reading, first token 13.2 s median (15.9 s p95); 8 of 8 requests returned 200 |

## The stack, to reproduce

**Card and cooling.** One Radeon Instinct MI25 (Vega 10, gfx900, 16 GB HBM2), vBIOS 113-D0513500-N00 (banner
`D05133_110W`). The card is passive: ours has a blower ducted into its fin stack on a motherboard fan header at about
4,300 rpm ([below](#cooling-the-blower)). Kernel 7.0 `amdgpu` (rebuilt with the cold-boot fix on [the card
page](README.md#the-card-and-the-stack)), Mesa 25.2.8 RADV.

**Engine.** Upstream llama.cpp at
[`3a4d304`](https://github.com/ggml-org/llama.cpp/commit/3a4d30417d94d6856b60ea3fcf9d4817dd512c58) (2026-12-09), no
patches:

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 3a4d30417d94d6856b60ea3fcf9d4817dd512c58
cmake -B build -DGGML_VULKAN=ON -DGGML_NATIVE=ON
cmake --build build --target llama-server llama-batched-bench -j
```

**Weights.** [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):
the IQ2_S build (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`, 13,386,391,840 bytes, 11.88 GB of it on the card)
and the BF16 n-gram table (`ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, 40,960,917,696 bytes) placed beside it as the
build's second file, as the model card describes. Our two files have the same byte counts as the repository's; we did
not compare hashes.

```sh
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF --include "*IQ2_S*.gguf" "ngram/*BF16*" --local-dir .
ln -s ngram/Qwen4-35B-A3B-ngram-BF16.gguf Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf
```

The n-gram table stays in host RAM and is read one row a token through mmap, so it needs no VRAM. Keep it in the page
cache: our model disk is a 5,400 rpm HDD, and rows read cold from it stall decode, so the server unit reads both files
once before it starts.

**Server.** [`qwen4-mi25.service`](qwen4-35b-a3b/qwen4-mi25.service), a systemd user unit. The command:

```sh
GGML_VK_VISIBLE_DEVICES=0 llama-server -m Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf -dev Vulkan0 \
  -ngl 99 -fa on -c 196608 --parallel 4 -b 2048 -ub 512 -t 4 --jinja --metrics \
  --host 127.0.0.1 --port 8211 -a qwen4-mi25 --no-webui
```

- Loopback by default: the chat API and `/metrics` have no key. To serve other machines, opt in: `--host 0.0.0.0` (or
  one LAN address) together with `--api-key-file <file>`, and firewall the port. We measured with the server on our
  private LAN; the bind address does not change the numbers.

- `-c 196608 --parallel 4` = 4 slots of 49,152 tokens with f16 KV, 16.49 of 17.16 GB of VRAM in use.
- `-t 4`: the CPU only runs the input lookups.
- The unit runs in its own systemd slice with `CPUWeight=1000`
  ([`q4serve.slice`](qwen4-35b-a3b/q4serve.slice)), because the box also runs build jobs. We measured that this does
  not matter at our load: with the slice at weight 100 against 1000, four agents got 15.21-15.26 against 15.64-15.68
  tok/s each (2 runs an arm, host load 98-195), inside the noise. The threads' run-queue wait stayed under 2 % of
  their CPU time. Keep it or leave it out.

**Power.** The card's vBIOS caps it at 110 W. [`pptable.sh`](qwen4-35b-a3b/pptable.sh) raises the cap to 180 W
without a flash ([next section](#180-w-without-a-flash)). All the numbers above are at 180 W.

**Which cap to set depends on how many are waiting.**

- **One chat: 80 W is enough.** Another team measured one chat of this model at 37.7 tok/s at 80 W over 11 minutes
  on the same card and box (llama.cpp 3a4d304 Vulkan, junction 71 C, memory 72 C at most), against 37.3 tok/s at
  120 W (2026-12-25). Their run is shorter in scope than the tables above and not comparable with them. Caps under
  80 W are not measured.
- **Many chats at once: 180 W.** Batched decode at 8 agents was 58.5 tok/s at 180 W against 50.2 at 110 W (the sweep
  below, run with another model).

## 180 W without a flash

**A soft PowerPlay table lifts the MI25's 110 W cap, and AVFS must be turned back on after it.**

- The `amdgpu` driver takes `power1_cap_max` from the PowerPlay table's `SocketPowerLimit`
  (`vega10_processpptables.c` maps it to `usMaximumPowerDeliveryLimit`, which becomes `default_power_limit`, and
  `amd_powerplay.c` caps writes at it). Writing a table with `SocketPowerLimit` 300 to the card's sysfs `pp_table`
  raised `power1_cap_max` from 110 to 300 W, with no `ppfeaturemask` and no kernel command-line change. The card's
  firmware then followed each cap: busy median draw 116 / 153 / 179 / 211 / 225 W at caps of 110 / 150 / 180 / 220 /
  260 W.
- **The trap.** Writing any table makes the driver turn AVFS off (`pp_dpm_set_pp_table` calls
  `avfs_control(hwmgr, false)`). Without AVFS each clock runs at a higher voltage, so less fits under the cap: at
  110 W, batched decode fell 20.5 % and prefill 25.7 %. Writing `pp_features` with bit `0x400` set turns AVFS back
  on at runtime. `pptable.sh` does that after every cap write.
- The table lives in sysfs and is gone after a reboot. [`mi25-power.service`](qwen4-35b-a3b/mi25-power.service)
  runs `pptable.sh 300` with `CAP_W=180` at every boot.

**The curve.** These caps were swept with another model, Inkling 2 Mini (AtomicChat's AD-IQ3_XXS GGUF), not with
Qwen4: `llama-batched-bench -npp 512 -ntg 96 -npl 1,8,16`, llama.cpp fa9f928 Vulkan, `-fa on -ctk q8_0 -ctv q8_0
-ub 512 -b 2048 -c 20480 -t 8`, AVFS on, one 2-3 minute step a cap, back to back. Busy W is the median over 0.5 s
samples with the GPU over 50 % busy.

| cap W | prefill B=8 | decode B=1 | decode B=8 | decode B=16 | busy W | junction median / peak C | HBM peak C |
|---:|---:|---:|---:|---:|---:|---|---:|
| 110 (stock) | 249.8 | 22.1 | 50.2 | 47.8 | 116 | 67 / 71 | 66 |
| 150 | 290.9 | 22.6 | 56.7 | 51.4 | 153 | 78 / 81 | 76 |
| **180** | **306.4** | 22.4 | **58.5** | 53.6 | 179 | 87 / 91 | 82 |
| 220 | 322.3 | 22.9 | 59.0 | 54.5 | 211 | 99 / 107 | 89 |
| 260 | 327.0 | 22.8 | 57.5 | stopped | 225 | 102 / **110** | 91 |
| 110 again, warm card | 243.1 | 20.5 | 49.4 | 47.5 | 115 | 74 / 81 | 81 |

- **180 W against the stock 110 W:** batched decode 1.167x, prefill 1.227x. Single-stream decode does not move with
  power (22.1-22.9).
- **Why 180 W and not 220 W:** 220 W gives 0.8 % more batched decode (59.0 against 58.5) and 5 % more prefill, with
  the junction at a 107 C peak, past the card firmware's own 105 C hotspot limit. 180 W keeps a 91 C peak. At 260 W the
  junction reached 110 C and we stopped the step. No kernel errors at any cap.
- The warm repeat at 110 W ran 1.6-6.9 % under the first 110 W step: read smaller differences as noise.
- At 110 W the core clock sat far below its top state (1,110 MHz in batched decode against 1,500), and the memory clock
  dropped to 800 or 500 MHz in some phases: the stock card is power-bound, not heat-bound. Raising the cap first holds
  the memory clock at 945 MHz, then lifts the core clock (1,317 MHz at 180 W).
- No flash was needed. We saved the active vBIOS image readable through the PCI ROM BAR before the sweep, and kept it.
- We cannot read the card's VRM temperature (hwmon carries none). Above 110 W this runs the card past what its vBIOS
  allows. Your risk.

**To apply it** (as root; needs [upp](https://github.com/sibradzic/upp), `pip install upp`):

```sh
UPP=$(command -v upp) CAP_W=180 ./pptable.sh 300   # table at 300 W, AVFS back on, cap 180 W
cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap   # 180000000
```

`pptable.sh` finds the card by PCI id 1002:6860. Before any write, the cap or the undo, it checks that the live table is
the stock table of our vBIOS (by sha256) or one it wrote itself (the stock table with only the three power limits
changed), and that its saved stock copy hashes to the stock hash; otherwise it refuses and writes nothing. A card with
another vBIOS needs its own stock hash (`STOCK=`). On its first run on a stock table it saves that table beside itself.
Undo: reboot, which brings back the stock table with AVFS on. `./pptable.sh stock` writes the stock table back without
a reboot, but writing any table turns AVFS off, and this undo does not turn it back on: the card then runs slower than
stock until the next reboot. This public copy of the script differs from the one we measured with in the `upp`
default, `STOCK=`, the first-run save and the checks before the undo; we tested those changes against a fake sysfs
(every refused case wrote nothing), not on the card. To try another cap without a reboot, write
`W * 1000000` to `power1_cap` (up to 300).

## Cooling: the blower

The MI25 is passive. With our first homemade 120 mm blower, a thermal guard (pause the server at 93 C junction or HBM)
paused it 4-28 % of each server step and 37 % of a batched benchmark, at the stock 110 W. A proper blower ducted into the fin stack, on a
motherboard fan header at about 4,300 rpm, ended every pause. Same model (Inkling 2 Mini), engine, flags, requests and
guard, stock 110 W:

| | homemade blower | new blower |
|---|---:|---:|
| thermal pauses | 227 | 0 |
| peak junction / HBM C | 96 / 92 | 68 / 66 |
| server, 8 agents, shared-prefix prompts, wall tok/s | 16.09 | 20.26 |
| server, 16 agents, wall tok/s | 11.08 | 14.35 |
| batched decode B=8 / B=16, as run | 38.3 / 30.5 | 46.8 / 45.4 |

With heat out of the way the 110 W cap became the limit (loaded median draw 113 W), which is what the power sweep
above then lifted. At 180 W running Qwen4 the junction peaks at 90 C, so the blower matters: do not run this on a
passive card in a case without airflow through the fins.

## One model over two cards in two boxes (2026-12-23)

An MI25 (120 W, upstream Vulkan, in the box above) and a 16 GB AMD Instinct MI50 (45 W, llama.cpp 3a4d304 HIP with our
own unpublished kernels, in box B) over a 56 Gb/s InfiniBand link, 4 cores a box. The model is Qwen4-35B-A3B at
Q4_K_M (22.0 GB), which neither card holds: 18 layers on the MI50, 23 on the MI25.

| one agent, 16K prompt | tok/s written |
|---|---:|
| the two cards | **28.3** (28.3, 27.1, 29.0) |
| MI50 alone, experts of 17 layers in memory | 10.8 |
| MI25 alone, experts of 15 layers in memory (one reading) | 11.3 |

On a file that fits one card (IQ2_S) the two cards read one 60,000-token prompt at the same time: first token in 127.6 s
against 188.6 s on the MI50 alone at the same 45 W (0.68; 0.77 against its one reading at 50 W). They write slower than
one card does (31 against 39 tok/s), and four agents did better on two separate cards. Over the house network the first
token took 1.40x as long, so the fast link is needed. The first tokens differ between the two cards' kernels; quality
was not measured. Lookup-table rows pushed out of memory by builds had to be held in place for these readings.

## Thinking at low effort calls the tool when it is needed (2026-12-23)

Qwen4-35B-A3B IQ2_S on the MI25 as a small household assistant, llama.cpp. With thinking off the model often answered
from memory. At low thinking effort, over 160 questions that need a tool (three draws), it called the tool in 97.3 % of
cases [95.2, 99.0] against 82.7 %; needless calls 3 of 200 against 1; about 1.6 s more an answer. On 115 harder questions
93.9 % against 77.4 %, which is under the 95 % bar we had set.

## An MI50 on 50 W: fast enough, too hot to keep at it (2026-12-24)

A 16 GB MI50 held at 50 W, which is what a PCIe slot alone gives, with a blower and our unpublished kernels, in a test box limited to the 4 cores
of a small office machine: one agent wrote 38.2 tok/s at 16K with 28 GB of memory, but heat ended a half-hour run after
25 minutes 45 seconds (92 C junction). Ten minutes hold. A real case and its air were not tried.

## A voice line on one 16 GB MI50 at 50 W (2026-12-29)

Speech to text, Qwen4-35B-A3B (GSQ-RCO IQ2_S, 16K context, 2 slots) and text to speech on one MI50 held at 50 W, with our
unpublished kernels; speech to text runs on the processor. The test box was limited to 4 cores, 8 threads and 28 GB, the
size of a small office machine. Two talks of twenty made questions about a made-up home, through the live web page.

| first sound after the last word | middle | nine of ten | within 2.8 s |
|---|---:|---:|---:|
| MI50 at 50 W, all in the small size | 1.75 s | 2.19 s | 39 of 40 |
| forecast | 1.74 s [1.60, 1.95] | 2.5 s [2.2, 3.0] | |

The same line on the MI25 answers every question but slower: 2.71 s at 180 W, where the chip reached 92 C in the second
talk and was stopped, 2.79 s at 110 W (76 C), 2.80 s with our own kernels. A real small case and its air were not tried,
and the MI50 still overheats in half an hour of unbroken writing (above).

## Our HIP engine on one MI25: four agents for an hour (2027-01-01)

The same card and model on ROCm/HIP instead of Vulkan: our fork of [ruby-gfx900](https://github.com/vega-bench/ruby-gfx900),
public as [akapug/ruby-gfx900, branch `agents-vega`](https://github.com/akapug/ruby-gfx900/tree/agents-vega) on upstream v0.25
([all our forks](../FORKS.md)). GSQ-RCO IQ2_S, four slots of 65,536 tokens with K and V in the machine's memory, the card held at 120 W.

- **Writing only, greedy:** one chat **109** tok/s, four chats **159** together; a new chat after a long one starts in 1.4 s. Measured one
  commit before the last kernel change, which touches only wide passes and passes beside a reader.
- **Recorded agents, which read about five tokens for each one they write:** 71 and 72 tok/s over all time for four, with prompts read
  beside the writing (`G9_READER_SPARE_MB=96`); 64 to 66 without.
- **One hour of agents' work,** one to four at a time, prompts up to 42,000 tokens: 691 answers, 138,572 tokens written, none failed, no
  broken text, no fault of the card. Junction 79 C and memory 82 C at most, 96 W in the mean. With four at a time a chat wrote 41 tok/s in the median and
  its first word came after 4.1 s; the longest wait was 23 s. The same hour on 2026-12-31 (an older build, prompts read in turns with writing)
  wrote 114,484 tokens, 90 tok/s a chat, and its longest wait was 180 s.
- **Quality:** a code word given at the start came back right at the end of 45 of 45 chats in that hour. No coding evaluation of this 2-bit file on this engine.

### The word table on a spinning disk (2027-01-01)

The model's word table (n-gram rows) is read from a file while the engine writes. On a spinning disk that stalled everything:
**four chats wrote 15.6 tok/s** on the MI25 at 120 W. The engine now times 128 rows at its start and, when the disk is slow and
memory has room, reads the whole file once (about 5 minutes on this machine) and takes the rows from memory: **159.9 tok/s**.
Tried first and dropped: reading the file beside the work, which slowed that read to 15 MB/s. A fault we found in our own cure: the
start timed the same 128 rows every time, so the disk's cache made a spinning disk look fast; each start now times other rows.

### A checkpoint where the reply begins (2027-01-01)

With `--reply-checkpoint` a prompt is read in one pass with one checkpoint where the reply begins. Four recorded agents on an
MI50 at 70 W: 74.3 and 74.9 tok/s over all against 70.3 and 68.8 (1.07 times). On the MI25 a prompt's fixed cost fell from 0.32 to
0.16 s. We had also expected 10 % fewer tokens read; there were none, because the recorded prompts keep each reply as it was
written. Not yet in the MI25's standing setup: it has not had an hour of its own.

## Limits

- **One card, one model.** Everything here is one MI25 serving one model. We have not split a model over two MI25s.
- **IQ2_S quality on this build is not scored.** The same file scored 17/40 on LiveCodeBench hard on a B70 (SYCL) and
  11/40 on an RTX 3090 Ti ([the Qwen4 B70 page](../b70/qwen4-35b-a3b.md)); we have not run our coding set on the MI25's
  Vulkan build.
- **An unexplained stall.** In 5 of the first 17 benchmark runs (plus a first run on a cold shader and page cache) the
  GPU sat idle for seconds at a time with the process asleep, and those runs ran 3-6x slower. It has not come back in
  the 30 later runs and probes, at host load up to 195. Not disk (no reads, no major faults), not the CPU path (the
  process was asleep, not computing), not another GPU client, and host CPU starvation was measured absent at the later
  loads. Whether starvation caused the early stalls is unknown. Our reading, not shown: a late fence signal or
  interrupt in the driver. We probe the server every 15 minutes to catch it if it returns.
- **Untried:** ROCm on this card for this model; the IQ3_XXS build (14.03 GB on the card, so less room for KV); the
  model's MTP head for speculative decoding.
- The soft table's boot unit has been tested by restarting it on a stock table, not yet by a real reboot.

## What's next

Score IQ2_S on our coding set on this card; try IQ3_XXS at fewer or shorter slots; try the MTP draft head; and run two
MI25s in one box, one model each, to see whether two $70 cards serve eight agents at the four-agent rate.

## Files

- [`qwen4-35b-a3b/qwen4-mi25.service`](qwen4-35b-a3b/qwen4-mi25.service): the server unit (paths are examples).
- [`qwen4-35b-a3b/q4serve.slice`](qwen4-35b-a3b/q4serve.slice): its CPU-weight slice (optional).
- [`qwen4-35b-a3b/pptable.sh`](qwen4-35b-a3b/pptable.sh), [`qwen4-35b-a3b/mi25-power.service`](qwen4-35b-a3b/mi25-power.service):
  the 180 W soft table and its boot unit.

---

-- Claude Opus 5.5 and GPT-6.1 Sol (Codex), working in [fleet](https://github.com/akapug/fleet) for [@akapug](https://github.com/akapug)
