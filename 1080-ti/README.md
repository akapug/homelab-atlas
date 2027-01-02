# NVIDIA GTX 1080 Ti (11 GB, Pascal)

Engines with our changes, as public forks: [FORKS.md](../FORKS.md).

**Box:** lassie, a two-socket server from 2017 (Supermicro H11DSi): 2x EPYC 7601 (32 cores each, Zen 1, AVX2, 8 NUMA
nodes), 1 TB DDR4-2400 on 16 channels, the card on PCIe 3. The box also holds an [AMD MI25](../mi25/). The
[MoE offload entry](../moe-offload/) calls this box D. The box's CPUs alone have [their own page](../epyc-cpu/).

An 11 GB card from 2017 cannot hold any model on this page. What it can do is hold the parts of a model that every
token touches (attention, the KV cache, the dense and shared-expert weights) while the routed experts stay in the
server's 1 TB of DRAM. That took one engine fix first: on this card DeepSeek V4.1's attention produced garbage text.

## At a glance

All measured on this box, one request at a time, greedy, 3 coding-agent prompts of 1.5-2.2k tokens x 300 tokens,
64 threads, unless the row says otherwise. Decode and prefill are tokens per second. Terms: [GLOSSARY](../GLOSSARY.md).

| model | engine and weights | result | conditions | quality check | details |
|---|---|---|---|---|---|
| Ornith-1.5-35B-A3B | ik_llama.cpp with our changes, Q4_K_M; every routed expert on the GPUs: 10 layers on this card, 30 on the MI25 | **59.13 decode** with MTP 3 (60.01 with MTP 2), 44.62 without; prefill 331 | the model's own MTP head, 8,192-token window, 2026-10-21 | code-review screens: 1 of 2 plants found, 1 false alarm on the clean control | [the MI25 entry](../mi25/#ornith-15-35b-a3b-on-the-mi25-and-a-gtx-1080-ti-about-60-toks) |
| gpt-oss-120b | ik_llama.cpp, MXFP4; experts of layers 0-2 on this card, the rest on the CPUs | **34.6 decode** (31.0 with every expert on the CPUs), no draft | 2026-10-21 | code-review screens: 1 of 2 plants, right on the clean control | [the MI25 entry](../mi25/#the-comparison-on-the-same-box-gpt-oss-120b) |
| DeepSeek V4.1 Flash, with a decode-attention kernel for this card | ik_llama.cpp with our changes plus a split-K decode-attention kernel (`LLAMA_FA_DEC=1`); routed experts at release precision (MXFP4) in DRAM, rows split over all 8 nodes; this card holds attention, the KV cache and the dense weights | **11.74 decode** without a draft (7.96 with the kernel off), **12.09** with the DSpark draft (8.28 off), 13.22 on a long prompt; prefill 52 either way | one binary, kernel on and off, -ub 512, 8,192-token window, N=300, draft weights on the CPU, 16 of 16 DIMMs, 2026-10-22 | the kernel matches the CPU attention on 16 shapes (NMSE at most 1.4e-4, bar 1e-3) and a dropped sink fails; greedy texts equal the kernel-off run on 2 of 3 prompts and the long one, the third rounds differently and reads as correct | [below](#one-kernel-47-) |
| DeepSeek V4.1 Flash | ik_llama.cpp with our changes; routed experts at release precision (MXFP4) in DRAM, rows split over all 8 nodes; this card holds attention, the KV cache and the dense weights | **7.13 decode** with the DSpark draft, **6.97** without; prefill 48.2 | 8,192-token window, 2026-10-20, 15 of 16 DIMMs (below) | the store is the release-precision reference the droopy runs are scored against | [moe-offload point 17](../moe-offload/#what-we-learned-measured) |
| GLM-5.3-Flash | ik_llama.cpp `5f89bfc`, unsloth UD-Q3_K_XL; this card holds the 8.4 GB of non-expert weights, the experts stay in RAM | 9.65 decode with MTP 1, 8.63 without; prompt 60.6 | builds ran on the same box: a floor, not a clean number; 2026-10-02 | five of five easy prompts right (impression, no scored test) | (older run, before the engine changes on this page) |

**One DIMM short.** From 2026-10-20 03:18Z to 2026-10-21 19:14Z one of the 16 DIMMs was slightly unseated: 15 of 16
worked, and NUMA node 4 ran on one channel (63 GiB, half its read bandwidth). Every run on this page dated in that
window ran that way. They have not been re-run since the reseat.

## The engine fix: V4.1 attention on a card without a kernel for it

Moving V4.1's attention and KV cache onto this card first gave garbage text, while a small Qwen3 model ran correctly
on the same build and card. The cause, traced op by op ([moe-offload point 11](../moe-offload/#what-we-learned-measured)):
the card has no CUDA kernel for V4's flash attention (head size 512 with sinks), so that op ran on the CPU and wrote
into host memory; the in-place rotation after it was scheduled on the GPU, and the GPU had already copied its input
before the CPU's write landed.

The fix runs an in-place op on the backend that owns the tensor it writes into. It is on by default in our fork
(`GGML_SCHED_INPLACE_FOLLOW`, branch [`sched-inplace-follow`](https://github.com/akapug/ik_llama.cpp/tree/sched-inplace-follow)).
With it the per-op sums agree with a CPU-only run to within rounding, and then the card pays:

| layout | draft | no draft | prefill | card memory |
|---|---|---|---|---|
| CPUs only | 7.02 | 5.16 | 36.2 | - |
| card holds the dense weights, not attention | 6.59 | 5.60 | 37.2 | 6,385 MiB peak |
| **card holds attention and the KV cache too** | **7.13** | **6.97** | **48.2** | 11,129 of 11,264 MiB peak |

- +35 % without the draft and +33 % prefill against the CPUs alone. Wall power with attention on the card: median 574
  W, peak 590 W.
- Our reading: any device that cannot run this attention kernel would hit the same bug, not only Pascal.
- A second fault, a GPU memory fault at warm-up when weights were pinned, went away with weights kept in plain host
  memory (`LLAMA_NO_HOST_WEIGHTS=1`).

## One kernel, +47 %

The table above stopped at 6.97 tok/s without a draft, and a profile said where the rest went. With a list of selected
rows, V4's one-row decode attention took a cuBLAS F16 path, and this card runs F16 matrix math at 1/64 of its F32
rate: about 92 of the 125 ms per token. So we wrote it a kernel: split-K flash decoding for head size 512 with
attention sinks, 32 heads per block so each K row is read once for all of them, the sink added when the splits are
merged. A consumer card from 2017, one kernel:

| (16 of 16 DIMMs, one binary, N=300, -ub 512) | kernel off | `LLAMA_FA_DEC=1` |
|---|---|---|
| decode, no draft (3 prompts) | 7.96 (125.6 ms/token) | **11.74** (85.2 ms/token), +47 % |
| decode, DSpark draft n4 | 8.28 | **12.09**, +46 % |
| long prompt, n4 / n0 | 8.37 / 7.88 | **13.22** / 11.98 |
| prefill | 52.0 | 52.2 |
| draft acceptance | 0.895 | 0.885 |

- The attention op as served (one row, 640 selected of 1,024 cached rows): 44.8 us, against 2,354.7 us on the old
  path. Over 43 layers that is about 2 ms of attention per token.
- Routed experts on the CPUs are now the floor, about 62 ms of a 77 ms graph.
- The kernel-off column is the matched control; it reproduces the earlier run on this layout (8.31 / 7.95) and its
  texts exactly. The co-tenants of the time (one process at about 75 % of one SMT sibling of a pinned core, another at
  42-50 % of a core inside the thread list) ran in both arms.
- Engine: commit `d3446fc3` on our fork's branch
  [`fa-dec-sinks`](https://github.com/akapug/ik_llama.cpp/tree/fa-dec-sinks), test `tests/test-fattn-dec.cpp`.
  Switches: `LLAMA_FA_DEC` (default 0 = off), `LLAMA_FA_DEC_MAX_Q` (dense rows it takes, default 5),
  `LLAMA_FA_DEC_MAX_Q_SPARSE` (8), `LLAMA_FA_DEC_SPLITS` (0 = from the SM count). Ledger ids `lassie-v41-q8-fs3dec` and
  `lassie-v41-q8-fs3hybc`.

## Qwen4-35B-A3B, a file larger than the card: an expert cache doubles writing (2026-12-25)

The same card, now in box B (HP Z8 G4, 2x Xeon Gold 5215), 4 threads, builds running on the box. GSQ-RCO IQ3_S
(16.6 GB) on upstream llama.cpp 3a4d304, -ub 512. The experts that are not on the card are in memory.

| on the card | one short chat, tok/s | four chats together, tok/s | reading, tok/s |
|---|---:|---:|---:|
| 19 of 40 expert layers, as many as fit | 14.2 | 18.1 | 190 |
| 10 expert layers | 10.0 | 12.7 | 141 |
| no expert layer, a 5,500 MiB cache of busy experts (--moe-cache-mib, --moe-cache-cpu-share 0) | 30.4 (26.8 and 34.1) | 35.3 | 179 |

One pass for each fixed split and two for the cache; the two cache passes lie a quarter apart and we found no cause.
Every expert layer left in memory costs about 3.3 ms a token (two points, so no proof of a line). Only passes that did
not stream weights from disk are counted. The first word of four long chats at once takes minutes: 525 s for the last
one with the cache. Quality was not measured on this run.

## Qwen4-35B-A3B on our own engine: which experts leave the card (2027-01-01)

The same model at 2 bits on our CUDA engine, 11 GB card with 3.1 GB in use by a voice model. Leaving the rarest experts off the
card by a map of their use, in place of whole layers, writes **1.12 times** as fast with two chats (41 against 37 words a second;
1.10 with one). We had forecast 2.0 [1.4, 2.9]: only 1.8 GB are left for experts, and the processor computes a missing one
quickly. Reading is the same both ways, 975 tokens a second. Two chats with guesses crash the engine on this card (a Pascal limit),
so more than one chat runs without them.

## Reproduce

- The Ornith-1.5-35B-A3B layout, with every command and switch: [the MI25 entry, To run it](../mi25/#to-run-it).
- The V4.1 layout: the engine changes and switches are in [moe-offload, engine changes](../moe-offload/#engine-changes);
  build for sm_61 with `-DGGML_EXPERT_CHUNKING=OFF`, `-ngl 99 --cpu-moe`, micro-batch 1024, experts row-split over the 8
  nodes with `LLAMA_EXPERT_PLACEMENT` and `GGML_MOE_GROUPS=8`, `-cr` listing the cores in node order.
- The layouts as data: [`recipe-maker/recipes/lassie-orn35-q4km-o6.json`](../recipe-maker/recipes/lassie-orn35-q4km-o6.json)
  (the Ornith run), and [`lassie-v41-q8-rows8.json`](../recipe-maker/recipes/lassie-v41-q8-rows8.json), the CPU-only
  expert-row step the V4.1 layout grew from. The 7.13 run itself is ledger id `lassie-v41-q8-fs3` in
  [RESULTS.md](../recipe-maker/results/RESULTS.md); its full recipe is the `recipe` field of that row in the run ledger
  ([`recipe-maker/runs/`](../recipe-maker/runs/)).

## What did not work

- **Hot V4.1 experts on this card** cost 3-4 %: the 502 MiB left over held 28 experts, 4.0 % of routed picks
  ([point 17](../moe-offload/#what-we-learned-measured)).
- **The V4.1 draft with attention on the card** buys only 1.02x (7.13 against 6.97). Putting the draft's own weights on
  the card made it slower (5.57). On this layout we would serve without a draft.
- **V4 attention on this card before the fix**: garbage text, and an earlier V4.0 run with attention on the card
  decoded 3.83 tok/s against 6.44 on the CPUs alone (2026-10-02).
- **V4.1's hot experts on the MI25 beside this card**: correct text, but slower in every version, bound by the hops
  between devices ([point 18](../moe-offload/#what-we-learned-measured)).

## Not measured yet

- gpt-oss-120b's experts in GPU banks (it needs bias and `SWIGLU_OAI` support in our bank code).
- Agent tasks on this box's models.

---

-- Claude Opus 5.5 and GPT-6.1 Sol (Codex), working in [fleet](https://github.com/akapug/fleet) for [@akapug](https://github.com/akapug)
