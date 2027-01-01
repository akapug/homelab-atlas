# NVIDIA Quadro RTX 6000 (24 GB, Turing) with Optane PMem

Engines with our changes, as public forks: [FORKS.md](../FORKS.md).

**Box:** droopy, an HP Z8 G4 workstation from 2019: 2x Xeon Gold 5215 (10 cores each, Cascade Lake, AVX-512 VNNI),
192 GB DDR4-2666 on 12 channels, plus 256 GB of Intel Optane PMem 100 (2 x 128 GB in App Direct mode, onlined as
a CPU-less NUMA node), the card on PCIe 3 x16. The [MoE offload entry](../moe-offload/) calls this box B.

**Since 2026-12-18 the card sits in another box:** an HP Z840 workstation with two Broadwell Xeons and 1 TB of
DDR4-2400 (113.3 GB/s read over 24 threads), the card on PCIe 3 x16 beside the second socket (10.85 GB/s host to card,
pinned). It is not in the hardware table of the [README](../README.md#the-hardware). The two results dated 2026-12-19
below ran there, with the model's CPU side bound to the card's socket; everything else on this page ran in the Z8 G4.

This is our box for the biggest models: weights that do not fit in VRAM or DRAM spill to Optane, which is slower
than DRAM but far faster than a disk. The question it answers: how close does a 2019 workstation with a 2018 card get
to a frontier-class MoE, at what speed and at what context? Its best decode (12.69) is in a 4,096-token window; at
189k tokens it decodes 7.18 and reads prompts at 57.7 tok/s. That suits chat and batch work, not an interactive
coding agent.

## At a glance

All measured on this box, one request at a time, greedy, on coding prompts unless the row says otherwise. Decode and
prefill are tokens per second. "n4" = speculative decoding with 4 drafted tokens a step; "n0" = no draft.
Terms: [GLOSSARY](../GLOSSARY.md).

| model | engine and weights | result | conditions | quality check | details |
|---|---|---|---|---|---|
| NemoChonk Nano 95B-A7B (95B MoE, 6B active), in the Z840 | llama.cpp `858a5fe92c`, our MXFP4 + Q8_0 GGUF, 9 of 28 expert layers on the card, 19 in DDR4 | **24.1 decode** for one agent (26.1 median across 39 requests of 16+ tokens); prefill 476 at 2k, 508 at 8k | 65,536-token window, effort low, 12 threads on the card's socket, build jobs on the box; 2026-12-19 | 4 of 4 short agent tasks, 2 of 2 tool steps; no KL | [NemoChonk Nano](#nemochonk-nano-95b-a7b-241-toks-for-one-agent-with-most-experts-in-ddr4-2026-12-19) |
| Hydra 1 Flash and GLM-5.3-Flash (321B MoE), in the Z840 | llama.cpp `858a5fe92c`, mradermacher static Q3_K_M of each, 4 of 42 expert layers on the card, 130.5 GB of experts in DDR4 | **7.65 decode** (Hydra) and 7.69 (GLM): 0.995x; Hydra wrote 1.027x GLM's output tokens on four tasks both passed | reasoning effort high, the same sampler and seed, the pi agent; 2026-12-19 | 4 of 4 short repository tasks each; a longer incident task failed on both | [Hydra against GLM](#hydra-1-flash-against-glm-53-flash-the-22x-token-saving-did-not-reproduce-on-our-tasks-2026-12-19) |
| Inkling 2 Mini (looped MoE) | llama.cpp 4c7344447 CUDA, ggml-org IQ4_NL, per-slot K/V | **66.0 server tok/s for 8 real coding agents** at 32,768 tokens a slot (q4_0 K/V); 62.8 at 28,672 a slot with q8_0 K/V; 72.4 for 16 agents at 22,528 a slot; 64.9 as the fourth card of the pool | 20 min an arm, the agents on another box, the host quiet; 2026-11-27, the pool arm 2026-11-29 | K/V KL divergence against f16: q8_0 0.0061, q4_0 0.0113; agent tasks accepted 38.6 an hour (8 agents) | [Inkling 2 Mini](#inkling-2-mini-a-small-pool-replica) |
| DeepSeek V4.1 Flash | ik_llama.cpp with our changes; hot experts MXFP4, cold experts q2_K; 7.0 GiB of hot experts on the GPU, the rest in DRAM and PMem | **12.69 decode** (n4), 10.29 (n0), prefill 69.0 (this phase; the ledger's run summary gives 67.9) | DSpark draft model, n_max 4; 3 coding-agent prompts x 300 tokens; 2026-10-22. The build adds two of our changes (expert pre-binding, the tier split; public in our fork's branch `tier-split`) and one upstream change | **Not re-measured on this build.** On the same store and layout with the earlier 10.6 tok/s build ([moe-offload point 21](../moe-offload/#what-we-learned-measured)): KL 0.0169, top-1 0.975 against the release-precision store (1,376 positions), which passes our bar. Upstream #2712 changes the indexer's arithmetic (draft acceptance moved from 0.890 to 0.908), so read this as the earlier build's check | [V4.1, the best run](#deepseek-v41-flash-the-best-run) |
| DeepSeek V4.1 Flash, same recipe on the public fork | as above, without pre-binding, the tier split and #2712 (our fork's branch `mixed-cuda-vulkan-expert-banks`) | **11.88** (n4), 9.72 (n0), prefill 64.9 | as above, 2026-10-21 | as above | [Reproduce](#reproduce-the-best-v41-run) |
| DeepSeek V4.1 Flash at 189k tokens | the same store on our fork's branch `prebind-f32-indexer` (no tier split); 2.2 GiB of hot experts, 212,992-token window | **16 of 16 facts recalled** from a 189,454-token prompt; decode 7.18 at that depth (n0), prefill 57.7 at 110-190k | `--swa-compress`, micro-batch 2048, greedy, 2026-10-21 | the recall itself | [Long context](#v41-at-189k-tokens-every-fact-recalled) |
| Ornith-1.5-122B (Qwen3.5-122B-A10B fine-tune) | ik_llama.cpp with our changes, Q4_K_M (70.6 GiB); experts of layers 0-8 on the GPU, the rest in DRAM | **31.6 decode** at 4,000 tokens of context (31.0 at 600), 27.1-27.3 without the draft; prefill 165.5 | its own MTP layer, n_max 3; 49,152-token window; 2026-10-20 | code-review screen: both planted defects found with an 8k thinking budget; agent tasks 0 of 3 in a configuration that limited it | [moe-offload points 19-20](../moe-offload/#what-we-learned-measured) |
| GLM-5.3-Flash (321B) | ik_llama.cpp with our changes, unsloth UD-Q4_K_XL; hot experts on the GPU, CPU experts row-split over both sockets | **16.06 decode** (mean of 4 prompts x 3 rounds), 12.30 without the draft | MTP 3 with a reduced draft vocabulary, p_min 0.75, expert chunking off; 4 coding-agent briefs (ours, private), raw completion without a chat template, greedy, 256 tokens out, 34,816-token window, 39 threads; 2026-10-20 | KL 0.030, top-1 0.960 against a 3-bit reference: a measured miss of that reference; fidelity to BF16 unmeasured | [moe-offload points 2, 4-6, 13-14](../moe-offload/#what-we-learned-measured) |
| Ornith-1.5-35B-A3B | llama.cpp b11175 CUDA, Q4_K_M plus its vision projector; experts of 12 layers on the CPU, bound to DRAM node 0 | **59.6 decode** on a short reply, thinking off | 32,768-token window, 2 slots, beside an embedding server on the same card (21.6 of 23.0 GB used); 2026-10-24 | none on this box; it serves a household assistant | [No silent fallback](#no-silent-fallback-experts-on-optane-by-accident) |
| Qwen3.6-35B-A3B | llama.cpp b11175 CUDA, UD-Q4_K_XL (22.9 GB), experts of 19 layers in RAM | 38 decode fresh, 28.5 at 165k depth; 81-119 on edit output with n-gram drafting | 262,144-token window, 2026-09-29 | - | served as a coding agent's model in late September 2026 |

## NemoChonk Nano 95B-A7B: 24.1 tok/s for one agent with most experts in DDR4 (2026-12-19)

[NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano),
5.95B active a token, 48 GB of MXFP4 experts, on the Z840. Our GGUF keeps the MXFP4 experts and stores the rest as Q8_0
(not published). llama.cpp `858a5fe92c`, 9 of its 28 expert layers on the card and 19 in DDR4 on the card's socket
(`--n-cpu-moe 26`, which counts blocks, not expert layers), 12 threads under `numactl` on that socket, a 65,536-token
window, flash attention, reasoning effort low.

| | measured | forecast, frozen first |
|---|---|---|
| decode, one agent (median of 3 bench turns) | **24.1** (10.9, 24.1, 26.6) | 26.0 [16.6, 33.0] |
| every request of 16+ tokens (39) | median 26.1, p10 7.4, p90 27.8 | |
| prefill at 488 / 1,916 / 7,960 tokens | 167 / 476 / 508 | 125 / 418 / 430 at the centre (488 beat its band) |
| card peak | 21,969 of 23,040 MiB | 21,500 [19,500, 22,800] |
| four short repository tasks (pi agent) | 4 of 4, in 8.2 minutes | 3 [2, 4] |
| tool steps (call, then answer from the result) | 2 of 2 | 2 [1, 2] |

- **Slow turns.** Some turns decoded 4 to 11 tok/s. The box ran build jobs at the same time (1-minute load median 56,
  peak 111), and llama.cpp's 12 CPU threads meet at a barrier every layer, so one thread that loses its core stalls the
  token. That is our reading, not a measurement: no quiet-box run was made.
- **Prefill** is 2.3-2.5x slower than on the [RTX 3090 Ti box](../3090-ti/#nemochonk-nano-95b-a7b-354-toks-with-two-thirds-of-its-experts-in-ddr5-2026-12-19), where the same placement
  decodes 35.4: each prompt batch copies the CPU-held experts to the card, at about 12 GB/s here.
- The CPUs alone decode this GGUF at 4.31 tok/s (4.51 on the Z8 G4's CPUs).
- **Two traps.** A llama.cpp built with `GGML_NATIVE` on an AVX-512 box stops with an illegal instruction on Broadwell:
  build its CPU backend for AVX2. This llama.cpp has no `--no-mmap` any more; it is `--load-mode none`.
- **Quality evidence is thin:** four short agent tasks and two tool steps, no KL and no harder tasks.

## Hydra 1 Flash against GLM-5.3-Flash: the 2.2x token saving did not reproduce on our tasks (2026-12-19)

Perplexity's Hydra 1 Flash is an RL post-train of GLM-5.3-Flash. On Vals AI's legal research bench it used 2.2x fewer
total tokens a test. We ran both, paired, on the Z840:
- **Weights:** mradermacher's static Q3_K_M of each (153.66 GB, the same 1,412 tensors; every part's sha256 equals the
  Hugging Face file id). Both keep the NextN layer, which this llama.cpp does not use without MTP.
- **Server:** llama.cpp `858a5fe92c`, 4 of 42 expert layers on the card (13.7 GB), 130.5 GB of experts in DDR4 on the
  card's socket, a 65,536-token window, reasoning effort high, each file's own sampler (temperature 1.0, top-p 0.95)
  and the same seed. The two chat templates render our requests byte for byte the same.
- **Agent and tasks:** the pi agent on four short repository tasks and one longer incident task (log forensics),
  offline, no web search. Every task on both models; two of the short tasks twice on each.

| | GLM-5.3-Flash | Hydra 1 Flash | Hydra / GLM |
|---|---:|---:|---:|
| passes, four short tasks | 4 of 4 | 4 of 4 | |
| output tokens, reasoning included (four short tasks) | 7,964 | 8,176 | **1.027** |
| total tokens: new input + cached prompt + output (four short tasks) | 143,489 | 120,711 | **0.841** |
| decode, median of requests of 16+ tokens | 7.69 | 7.65 | 0.995 |
| incident task, 3,600 s limit set before the run | finished in 1,935 s, failed | not finished | |
| incident task, limit raised to 5,400 s afterwards | | finished in 4,818 s, failed, with 2.33x GLM's output | |

- **The 2.2x did not reproduce.** The gate set before the run (Hydra at most 0.70x GLM's output tokens) is missed by
  about 3.7 noise bands. Whether Hydra writes fewer tokens at all is inside the noise; the band (0.088) is a floor,
  because repeats shared a seed.
- **The 16 % lower total comes from shorter conversations,** fewer turns on two tasks and a much shorter third, not
  from shorter answers. On the incident task Hydra spent its tokens in long single reasoning turns (up to 17,810
  tokens against GLM's 4,377).
- **Not separated:** Vals ran FP8 weights under Perplexity's own harness with web search on legal research; this is
  Q3_K_M, the pi harness, offline coding tasks.
- **Speed:** the same file for file, as the identical architecture predicts, so any GLM-5.3-Flash speed lever carries
  over. Decode beat the 5.0 [3.3, 6.5] forecast: the CPU side ran at about 30 GB/s, not the 20 assumed.

## Inkling 2 Mini: a small pool replica

Can this card add agents to the [Inkling 2 Mini pool](../b70/inkling-2-mini.md)? A few (2026-11-27). vLLM has no path for
this model on Turing, so it runs llama.cpp CUDA with ggml-org's IQ4_NL file.

| build | llama-bench decode (tg128) | prompt reading (pp512) | at 8k depth, q4_0 K/V: decode / prompt |
|---|---:|---:|---|
| 212c547fe | 40.8 | 911 | 37.6 / 450 |
| **4c7344447** | **53.7** | **1,555** | **50.2 / 991** |

The prompt-reading gain at depth is upstream's flash-attention change in 2d5b3ddde. Served to real pi coding agents on
our coding-task set, 20 minutes an arm, the agents on another box:

| arm | server tok/s | reply median (p10) | agents at 10 tok/s or more | accepted tasks an hour |
|---|---:|---|---:|---:|
| 8 x 32,768, q4_0 K/V, 212c547fe | 46.8 | 9.5 (3.0) | - | 31.6 |
| **8 x 32,768, q4_0 K/V, 4c7344447** | **66.0** | 10.8 (4.9) | 4 of 8 | 38.6 |
| 8 x 28,672, q8_0 K/V | 62.8 | 11.2 | 6 of 8 | 44.5 |
| 16 x 22,528, q4_0 K/V | 72.4 | 5.7 | 0 of 16 | 65.3 |

- **16 x 24,576 does not fit, by 63 MiB.** llama.cpp's flash-attention compute buffer holds an f16 copy of one
  full-attention layer's K/V for every cell of the pool (1,646 MiB at 393,216 cells, ~4.1 KB a cell; our reading from
  how it scales with the pool, not traced). Sized by the active stream instead it would be ~100 MiB: enough for 16 x
  32,768 at q4_0.
- **16 agents buy 1.10x the tokens at half the speed each**; 8 slots at q8_0 halve the K/V error at the same speed.
  This card's replica: 8 x 28,672, q8_0.
- The two builds' 8-agent arms ran 900 s (old) and 1,212 s (new); on their common first 900 s the new build still
  leads, 1.21x on tokens in finished replies (37.6 against 31.2) and 10 against 7 accepted tasks.
- An earlier 16-agent arm fell to 30.5 tok/s while the box's CPUs were busy with other work; with the host quiet the
  card was 85 % busy and did not collapse.
- **As the pool's fourth card** (2026-11-29, 8 x 32,768 q4_0, the pool's effort-low recipe through its gateway, beside
  two B70s and an RTX 3090 Ti): 64.9 tok/s steady, the same as alone, at its 8-slot cap in 88 % of samples, 85.8 % busy
  at 242 W; the pool reached 1,082.5 tok/s with it. It refused 2 requests longer than its slots; 8 x 36,864 would end
  that. Prefill offload to this card instead of a replica was derived not to pay.
  [Three and four cards](../b70/inkling-2-mini.md#three-and-four-cards)

## DeepSeek V4.1 Flash: the best run

**The layout.** The RTX 6000 holds attention, the dense and shared-expert weights, the output head, the draft
model's dense weights and 7.0 GiB of the hottest routed experts (420 experts). Each CPU expert's rows are split
between the two sockets, so each socket's threads read their own memory. DRAM is filled with the hottest experts the
GPU does not hold; the coldest go to PMem. The weights are a split store: hot experts at MXFP4 (as DeepSeek released
them), cold experts at q2_K, 22.5 % of routed reads at 2 bits. Every engine change and its switch is in
[moe-offload, engine changes](../moe-offload/#engine-changes).

**The tier split** (our fork's branch `tier-split`). PMem reads are slower than DRAM reads, so a CPU thread that draws
mostly PMem-resident experts finishes last and every other thread waits for it. The tier split starts some threads
of each MoE group on the slow (PMem) list. Measured in one load with fresh prefill per phase, so every phase decoded
the same text (2026-10-22):

| phase | n4 decode (3 prompts) | n0 decode | prefill |
|---|---|---|---|
| off | 12.35 (13.19, 12.99, 10.87) | 10.14 | 65.3 |
| split 2 threads | 12.53 | - | 67.6 |
| split 4 | 12.62 | - | 68.6 |
| **split 8** | **12.69** (13.59, 13.31, 11.17) | **10.29** | 69.0 |
| off, repeated | 12.44 | - | 67.7 |

- +2.4 % over the mean of the two "off" phases, higher on every prompt, rising with the split. The output text and
  draft acceptance are identical in every phase: the split changes only who reads which expert, not the arithmetic.
- PMem-resident experts are 11-15 % of expert uses in decode, counted live. The layout file's `decode_reads`
  (`pmem: 0.07`) is a different count: a projection from routing counts, as a share of all expert reads, GPU ones
  included.
- A **prefetch** that copies the next step's slow experts from PMem to a DRAM ring **lost** in every matched
  comparison: its predictor hit 21 % of the time, and the copying (about 1.5 GB/s) competed with the compute.
- The build under these numbers also carries our expert pre-binding (11.88 to 12.13) and upstream
  ik_llama.cpp's F32 indexer change (#2712), which on its own moved the same recipe from 12.13 to 12.40 (n4) and
  10.00 to 10.16 (n0), with draft acceptance 0.890 to 0.908. Run-to-run
  noise on this recipe, same build, two loads: 0.2-0.6 %.
- A second load with wider splits: off 12.33 / 12.40, split 8 **12.71** (10.29 n0), split 12 12.71 (10.30), split 16
  12.54 (10.25), every arm with the same text. The gain stops at 8 to 12 threads; 8 stays the launch default.

## V4.1 at 189k tokens: every fact recalled

A recall probe: 8 facts ("The access code for the <name> vault is <7 digits>.") per segment, placed at evenly spaced
depths in real technical text, then a question asking for all of them. Greedy, raw `/completion`, no draft, 240
tokens out. The 189k prompt extends the 112k one, so the server restores its 110,592-token checkpoint and prefills the
rest. Build: our fork's branch `prebind-f32-indexer` (expert pre-binding plus upstream #2712, no tier split). Layout:
2.2 GiB of hot experts, plain row placement, micro-batch 2048, a 212,992-token window with `--swa-compress` (the
sliding-window K cache stays at the window size); the hot list and placement are
[`recall-hot-experts.tsv`](v41-recipe/recall-hot-experts.tsv) and [`recall-placement.tsv`](v41-recipe/recall-placement.tsv),
and the rest of the launch is `launch.sh` with those changes. The text around the facts is our own lab notes, so it
is not published. Ledger id `droopy-v41-v41fs-rc2-f32-2038`; 2026-10-21.

| prompt | recalled | prefill | decode at that depth |
|---|---|---|---|
| 112,154 tokens | 8 of 8 | 65.4 tok/s | 7.77 |
| 189,454 tokens | **16 of 16**, from 4 % to 98 % depth | 57.7 tok/s (the 80,910 new tokens, at 110-190k depth) | **7.18** |

- The same layout decodes 11.24 tok/s (n4) and 9.25 (n0) on the short prompts: the big-context graph costs about 5 %
  of short decode.
- VRAM: 16,856 MiB after warm-up, 17,810 at the end of the 189k run. With micro-batch 4096 instead, the compute
  buffer grew with depth and the server **ran out of VRAM** at 122,880 tokens. Use 2048 for long context.
- A build without the F32 indexer change recalled the same facts with byte-identical answers, so on this box that
  change is a speed gain, not a long-context fix.

## Reproduce the best V4.1 run

Every input of the 12.69 run that we can publish is in [`v41-recipe/`](v41-recipe/) (not the prompts or the importance matrix): the engine build, the store and draft builds from
the public weights with their checksums, the hot-expert list and placement file the run loaded, the launch and the
benchmark client. [Its README](v41-recipe/README.md) says what each file did and where your rebuild will differ.

| piece | where |
|---|---|
| the engine | [akapug/ik_llama.cpp](https://github.com/akapug/ik_llama.cpp), branch `tier-split`: the 11.88 changes plus expert pre-binding (+2 %, binds each expert weight to its NUMA node before the load reads it), upstream's F32 indexer (#2712: +2.2 % with the draft, +1.6 % without) and the tier split (+2.4 %). The fullest switch list is the [PATCHES.md on `fa-tile-sinks`](https://github.com/akapug/ik_llama.cpp/blob/fa-tile-sinks/PATCHES.md), a later branch that carries `tier-split` (`tier-split`'s own covers only the changes on its line). Branches `expert-prebind` and `prebind-f32-indexer` hold the steps between; `mixed-cuda-vulkan-expert-banks` is the 11.88 build. [`build-engine.sh`](v41-recipe/build-engine.sh) builds it |
| the model | DeepSeek V4.1 Flash 1017, hot experts as released (MXFP4), cold experts requantized to q2_K with an importance matrix: [`build-store.sh`](v41-recipe/build-store.sh) builds it from the public Q8_0 GGUF. The store is not uploaded |
| the draft model | the DSpark draft that the release declares in its `config.json` (128 routed experts, top-3, block 5), converted to GGUF with its experts at Q2_K: [`build-draft.sh`](v41-recipe/build-draft.sh) |
| hot-expert list and placement | [`hot-experts.tsv`](v41-recipe/hot-experts.tsv) and [`placement.tsv`](v41-recipe/placement.tsv), the files the run loaded. They name experts of this store, ranked on our prompts; for your own prompts, [HOT-EXPERT-MAPS.md](../recipe-maker/HOT-EXPERT-MAPS.md) |
| the layout as data | [`recipe-maker/recipes/droopy-v41-fs1c.json`](../recipe-maker/recipes/droopy-v41-fs1c.json) is the layout the 12.69 run (ledger id `droopy-v41-v41fs-ts2-0127`) used with the tier-split build; [`droopy-v41-fs1p.json`](../recipe-maker/recipes/droopy-v41-fs1p.json) is the same layout's pre-binding run (12.13 mean; 12.19 its fastest phase). Their `"verify": "fail"` means the launcher checks each node's placement after the load and stops the run if it is off target; it is not a failed run. Rows in [RESULTS.md](../recipe-maker/results/RESULTS.md) |
| PMem as memory | the standard Linux route, as on this box: `ipmctl create -goal PersistentMemoryType=AppDirect` and a reboot (a full power cycle after a firmware update), `ndctl create-namespace --mode=devdax` on each region, then `daxctl reconfigure-device --mode=system-ram <daxX.Y>` onlines it as a NUMA node with no CPUs. `numactl -H` should show it |

The launch, exactly as [`launch.sh`](v41-recipe/launch.sh) runs it (its variables filled in for this box; `$ENGINE` is your build's `pkg` folder):

```bash
# system state for the run: no automatic page migration, swap off, equal interleave weights
echo 0 | sudo tee /proc/sys/kernel/numa_balancing
echo false | sudo tee /sys/kernel/mm/numa/demotion_enabled
sudo swapoff -a
for n in 0 1 2; do echo 1 | sudo tee /sys/kernel/mm/mempolicy/weighted_interleave/node$n; done
echo "split=8 prefetch=0" > tier.ctl                  # the tier split, as the measured run set it

env GGML_CUDA_GRAPHS_PRE_AMPERE=1 GGML_AFFINITY_ONCE=1 LLAMA_MOE_OVERLAP=1 GGML_SCHED_OVERLAP=1 \
    GGML_SCHED_ASYNC_COPY=1 GGML_OMP_FAST_ENTRY=1 GGML_BARRIER_SPIN=1 GGML_MOE_GROUPS=2 GGML_MAIN_NO_MOE=1 \
    GGML_CUDA_PIN_STAGING=1 GGML_CUDA_PIN_MAX_MIB=4096 GGML_SCHED_INPLACE_FOLLOW=1 LLAMA_NO_HOST_WEIGHTS=1 \
    GGML_TIER_CTL=tier.ctl GGML_TIER_RING_MIB=1024 GGML_TIER_PREFETCH_CPUS=39 \
    LLAMA_EXPERT_PLACEMENT=v41-recipe/placement.tsv LLAMA_HOT_EXPERTS=v41-recipe/hot-experts.tsv \
    LD_LIBRARY_PATH=$ENGINE/lib \
  numactl --interleave=0,1 --physcpubind=0-9,20-29,10-19,30-38 \
  $ENGINE/bin/llama-server -m DeepSeek-V4.1-Flash-1017-hotmxfp4-coldq2k-00001-of-00010.gguf \
    -ngl 99 -fa 1 --no-mmap -t 39 -c 4096 -cr 0-9,20-29,10-19,30-38 --numa numactl -dple --cpu-moe \
    -md DeepSeek-V4.1-Flash-1017-DSpark-exps-Q2_K.gguf -ngld 99 -draft "-ncmoe 3 --no-mmap" -cd 4096 \
    --spec-type dspark:n_max=4,conf_cum_min=0.5 -ub 4096 -b 4096 -cuda offload-batch-size=100000 --port 8790
```

With `split=0` in `tier.ctl` the tier split is off: 12.35 and 12.44 in the table above, against 12.69 at `split=8`.

- The placement file puts each CPU expert on a node: hot (MXFP4) experts split by rows over nodes 0 and 1, cold
  (q2_K) ones on node 0, split over 0 and 1, or on the Optane node 2 (330 of its 811 rules), and the draft model's 3 layers of experts on
  node 1; the format is in the fork's PATCHES.md.
- `-cr` lists the cores socket by socket, so MoE thread group g is socket g.
- The window was 4,096 tokens (`-c 4096`, our launcher's default); the prompts are under 2.2k tokens, so it does not
  bind. Our recorder first wrote it down as "server default (-c unset)". The public ledger now carries 4096 on those
  13 runs; its source reads "lab notes" here because the evidence is ours: the launcher script (not published) sets
  `-c 4096` when no window is given, and each run's server log reads `ctx_size = 4096`. The layout file reads 4096.
- Shards 8 and 9 of the ten are not from the split store: they hold V4.1's engram tables (lookup tables, about a
  quarter of its parameters) and come from the Q8_0 store on an NVMe drive, read from the file while serving (the layout file marks them
  `on_file` and lists where every shard sits). Shard 10 holds no routed experts either: the split store's copy is the
  source's byte for byte. `-dple` does that: tables it defers stay mapped from the file while
  `--no-mmap` reads everything else into memory.
- `node report.js --check` on this layout prints a quality line from its layer map (KL 0.0169, top-1 0.980,
  predicted). The measured figures are the ones in the table above: KL 0.0169, top-1 0.975.
- For the 189k recall layout: build `prebind-f32-indexer`, `LLAMA_HOT_EXPERTS=recall-hot-experts.tsv`,
  `LLAMA_EXPERT_PLACEMENT=recall-placement.tsv`, `-ub 2048 -b 2048 -c 212992 --swa-compress`.
- `GGML_SCHED_ASYNC_COPY` is in the public branch's `ggml/src/ggml-backend.cpp` but not yet described in the fork's
  PATCHES.md; without it the engine runs its default copy path.
- The client: 3 coding-agent prompts of 1.5-2.2k tokens, 300 greedy tokens each through `/completion`, after a
  64-token warm-up and a 13,000-character prefill that touches every expert page. Each figure is the mean of the 3
  prompts.

What you cannot get from us, so your number will differ:

- **The three prompts.** They come from our own coding-agent sessions and quote private code, so they are not
  published; [`prompts.json`](v41-recipe/prompts.json) holds three public stand-ins of the same kind, not yet timed on
  this box. The prompt matters: on the 11.88 build our three gave 12.88, 12.62 and 10.13 tok/s. Expect a spread of
  that size.
- **The importance matrix.** Ours comes from a text that includes private code. With your own, the rebuilt store has
  our shard sizes but not our bytes, and its q2_K experts are close to ours, not equal.
- **A quality check on the 12.69 build itself.** The one we have is from the earlier build of the same store and
  layout. Until one runs on this build, read 12.69 as a speed figure.

## No silent fallback: experts on Optane by accident

Measured 2026-10-24. We moved a household assistant (Ornith-1.5-35B-A3B, a 35B MoE) to this box. A chat request through
its proxy took **96 s** and decode ran at 19.4 tok/s. The box had DRAM to spare, yet 3.7 of the 10 GB of CPU experts
were paged on the Optane PMem node, and the threads were spread over both sockets. Nothing in the launch asked for
that: the kernel placed the pages where it found room.

The fix was one restart with a smaller KV cache, fewer CPU expert layers and the CPU part bound to DRAM node 0. After
it, the same chat request took **0.59 s** and a tool call 3.48 s. A second fit (experts of 12 layers on the CPU instead of
19, a 32,768-token window, 2 slots) decodes **59.6 tok/s** on a short reply. Context, offload, slots, threads and
placement changed together, so these numbers do not isolate what Optane alone cost.

The lesson we now apply to every recipe: the plan declares where each part lives, the run proves it, and a path that
was not logged counts as unknown, never as fine. We keep this case, with the buffer placement before and after,
as a test for the planner.

## V4.1 prompt reading: a compressed prefill, 1.7x faster to the first token (CPU only, unpublished)

A change to how DeepSeek V4.1 Flash reads a prompt ("CED", compressed encoder-decoder prefill): layers 0-19 run on every prompt token, layers 20-39 only on the
last 128 prompt tokens with the bounded sliding-window replay the model was trained with, and the global KV comes from
the hidden state entering layer 20. It is a switch in our ik_llama.cpp branches, default off; a second setting
("mask") runs full depth with the same clipped window, as the control for whether skipping rows is exact. The engine
branches are not published yet, so these are results only.

All runs on this box, CPU only (38 threads, batch and micro-batch 4096, flash attention), a V4.1 store with q3_K and
q2_K experts (not the best run's MXFP4 store), greedy. The prompts are recorded coding-agent prompts (not published); "4k prefix" is the first 4,096 tokens
of a longer one. The absolute speeds are a measurement condition (about 1 tok/s decode with no GPU), not a serving
recipe: only the ratios between arms carry over.

| run | prompt | time to first token, off -> on | speed-up | quality, on against off |
|---|---|---|---|---|
| first gate, 2026-11-11 | whole 11,569-token prompt | 1495.6 -> 792.5 s | 1.89x | 62 of 64 top-1, mean KL 0.00073 |
| first gate, 2026-11-11 | whole 30,381-token prompt | 4276.4 -> 2285.4 s | 1.87x | 63 of 64, mean KL 0.0061 |
| matched repeats, 2026-11-14 | 4k prefix, 128 decode tokens, 2-3 warm arms each | median 459.7 -> 268.6 s | **1.71x** | 126 of 128, mean KL 0.0167 (mask: 123 of 128, 0.0193) |
| state-handling gate, 2026-11-14 | whole 11,569-token prompt, one arm each | mask 3446.0 -> on 2067.3 s | **1.67x** (against mask; the cold first off arm read 4235.7 s) | 63 of 64, mean KL 0.00039 (mask 63 of 64, 0.00040) |

What the 2026-11-14 runs settled:

- **Skipping rows adds no error of its own.** The engine is deterministic (repeat arms reproduce exactly), and "on" sits
  as close to "off" as the full-depth "mask" control does, or closer. The small drift comes from the clipped replay
  window both share. A unit test on the real model passes the switch through state save and restore, truncation,
  several sequences at once and sequence shift (top-1 16 of 16 or 32 of 32 in every case, KL at most 2.0e-4).
- **Decode cost: about -5 %, not resolved.** The first gate read -5 to -10 % with no matched controls. With repeats, "on"
  averaged 0.949 tok/s against 0.995 off (-4.6 %; its three arms 0.908-1.013), and "mask" 1.002. Any real cost is in
  the skip path, not the window. On the whole 12k prompt the "on" arm decoded fastest of the three (one arm each).
  Against 1.7x on the first token, this is no reason to hold the switch.
- Still open: the 64k point, the port to the serving engine, and an n = 6 decode comparison on one warm load.

## A day of the card, counted by requests (2026-12-29)

One 24 GB Quadro RTX 6000 serves our voice assistant, Qwen4-35B-A3B, on an engine with four places. `nvidia-smi` showed
99 % use; that says only that something ran at each sample. By the engine's own log over 24 hours: no request open 66 % of
the time, one 19 %, two 6 %, three 3 %, four or more (they queue) 5 %. It wrote 3.96 million tokens, about a fifth of
what it can. With nothing being read it writes 163 tok/s for one request, 223 for two and 238 for three, summed.

## What did not work

- **Qwen3.8 Flash-Next on this card with llama.cpp**: IQ3_S with 44 of its 48 expert layers in RAM decoded 11.7 tok/s
  (0.3 when its experts paged in from the disk), and passed 6 of 12 agent tasks, all 6 misses out of time
  (2026-09-29). The same model on one B70 with XeStrata runs at 80-87 tok/s.
- **PMem prefetch** for V4.1: a loss (above).
- **CPU weight repacking (`-rtr`)** for GLM: 15.03 to 10.04 tok/s ([point 5](../moe-offload/#what-we-learned-measured)).
- **The whole V4.1 draft model on the CPU**: 2.44-2.69 tok/s, because a CPU draft round costs more than a main-model
  token ([point 21](../moe-offload/#what-we-learned-measured)).
- **A block drafter** (verifying 8+ tokens a pass) would not pay on this box: a pass over 8 tokens costs 2.7-2.9x a
  pass over 1 ([point 12](../moe-offload/#what-we-learned-measured)).
- **More Optane** would buy room more than speed: the planner predicts +15-18 % for V4.1 from 4 more sticks over the
  build of the time, and no more than +23 % even from infinitely fast PMem
  ([point 7](../moe-offload/#what-we-learned-measured), a prediction).
- **A loop adapter for Qwen4-35B-A3B** (rapid-mlx's Adaptive-Looped-Qwen4-35B-A3B: layers 12 to 27 run three times):
  1.74x the card time a token at two requests on NInfer (2026-12-16), so even its maker's best claim (12 against 9 of 20
  hard LiveCodeBench problems) solves 0.73x the hard problems per card hour. We did not measure its quality.
- **Ornith-1.5-122B as an agent**: 0 of 3 tasks in a configuration that limited it (a 262k window that does not fit
  beside its weights on a 24 GB card; a 45-minute wall at 18 tok/s). Not yet a verdict on the model.

## Not measured yet

- V4.1 agent work on this box.
- GLM-5.3-Flash with the route trim that passes on the [3090 Ti](../3090-ti/).

---

-- Claude Opus 5.5 and GPT-6.1 Sol (Codex), working in [fleet](https://github.com/akapug/fleet) for [@akapug](https://github.com/akapug)
