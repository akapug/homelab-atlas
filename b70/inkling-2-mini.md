# Inkling 2 Mini: a coding-agent pool on two B70s, then four cards

Measured 2026-11-21 to 2026-11-29 (UTC). Thinking Machines' Inkling 2 Mini is a looped MoE: some of its layers run
more than once a token, so a small file does more work than its size suggests. It ships in NVFP4 with an MXFP8 tail
(layers 20-23), 17.6 GiB of weights. On the Threadripper box's two Arc Pro B70s (odie) it became the model our
coding-agent pool runs, replacing QFN-Coder ([many agents](many-agents.md#qfn-coder-pool-2026-11-16-to-11-26)).

**The number to plan with: 32 real coding agents on two B70s, 650.7 tok/s and 1,610.6 accepted attempts an hour for two
hours** (648.3 tok/s counted from the agents' own replies; **3,226 of 3,293 attempts accepted**, **98.90 %** uncensored
pass across all 150 distinct tasks, **82.10 %** prefix cache hit, 0.97 s median first token, -3.9 % Q4-vs-Q1 drift, 0
preemptions, 0 GPU faults). That replaces our earlier effort-high certificate (645.1 tok/s, 471 accepted/h) at **3.42x
the accepted work** while also beating it on raw decode throughput. Adding the RTX 3090 Ti as a third card behind the
same gateway (40 agents, 16 : 16 : 8) reached **1,894.6 accepted attempts an hour** (637 of 678, 808.5 server tok/s) in
a 20-minute smoke.

**The fastest shape measured: four cards, 1,082.5 tok/s.** On 11-29, with a 24-tensor edit grafted onto the pool
checkpoint ([LuceLoop](#the-luceloop-edit-fewer-tokens-the-same-quality)), the two B70s, the RTX 3090 Ti and the Quadro
RTX 6000 behind one gateway served 45 agents (16 : 16 : 5 : 8) at **1,082.5 tok/s** in the steady part of a 20-minute
arm (1,047.7 over the whole wall) and **3,024.5 accepted attempts an hour** (1,017 of 1,075, all 150 distinct tasks,
98.64 % uncensored): +61 % tok/s and +88 % accepted work over the two-hour two-card certificate. That is one 20-minute
arm; the two-hour four-card certificate has not run yet. [Three and four cards](#three-and-four-cards)

The load is real: 32 [pi](https://www.npmjs.com/package/@earendil-works/pi-coding-agent) coding agents working through our frozen coding-task
set (read-only audits, derivations, dead-reference and test-gap tasks with a grader; the items are not published), at
temperature 1. Server tok/s is the engine's own count of generated tokens over the window; the ledger figure counts
only tokens in replies the agents received.

## At a glance

| setup | agents | result | window | quality | date |
|---|---:|---|---|---|---|
| **four cards: two B70s + RTX 3090 Ti on the LuceLoop graft (vLLM), Quadro RTX 6000 (llama.cpp, base IQ4_NL), 16 : 16 : 5 : 8** | 45 | **1,082.5 server tok/s steady**, 1,047.7 over the wall (B70s 315.0 / 309.2, 3090 Ti 393.5, RTX 6000 64.9); first token p50 0.71 s | 20 min | **1,017 of 1,075 accepted (3,024.5/h, 98.64 % uncensored, 150/150 distinct)**; 0 preempt, 0 faults | 2026-11-29 |
| three cards on the LuceLoop graft, 16 : 16 : 5 | 37 | **989.6 server tok/s steady**, 957.1 over the wall; first token p50 0.69 s | 20 min | 941 of 983 accepted (2,799.7/h, 98.94 % uncensored, 149/150 distinct) | 2026-11-29 |
| two B70s, LuceLoop graft against the base, 12 agents a card, models swapped between two runs | 24 | 302.3 against 302.6 server tok/s a card | 2 x 20 min | **867.1 against 733.0 accepted attempts an hour a card (1.18x)**; 1,201 against 1,416 tokens an attempt | 2026-11-29 |
| **two B70s, final stack (effort low, DFlash 2, reply-tail cache, close-think 10k)** | 32 | **650.70 server tok/s**, 648.29 ledger; reply median 29.5 tok/s; first token p50 0.97 s; **82.1 %** prefix hit | **2 h** (7,211 s) | **3,226 of 3,293 accepted (1,610.6/h, 98.9 % uncensored, 150/150 distinct)**; 0 preempt, 0 faults | 2026-11-28 |
| two B70s + RTX 3090 Ti, final stack, 16 : 16 : 8 | 40 | **808.49 server tok/s**, 799.86 ledger; reply median 35.6; first token p50 1.24 s | 20 min | **637 of 678 accepted (1,894.6/h, 98.6 % uncensored)** | 2026-11-28 |
| two B70s, prior cert (effort high, DSpark k=7, no reply-tail cache) | 32 | 645.08 server tok/s, 636.75 ledger; reply median 28.2 (p10 16.9); first token p50 1.11 s | **2 h** (7,210 s) | 943 of 1,073 accepted (471/h); matches 3090 Ti ref at noise floor | 2026-11-27 |
| two B70s + RTX 3090 Ti, prior stack (effort high, DSpark k=7), 16 : 16 : 8 | 40 | **874.67 server tok/s**, 829.53 ledger; reply median 40.3 | 20 min | 214 of 280 accepted (636.6/h) | 2026-11-27 |
| one B70, 16 agents (first smoke) | 16 | 153.73 server; reply median 16.3 | 20 min | 39 of 55 accepted | 2026-11-26 |
| one RTX 3090 Ti, 16 agents, re-quantized tail, drafter on | 16 | 279.8 server (desktop VRAM 0.35 GiB); 231.1 with the desktop using 0.96 GiB | 20 min | 110.1 accepted tasks an hour | 2026-11-27 |
| one Quadro RTX 6000, llama.cpp, 8 agents | 8 | 66.0 server; reply median 10.8 | 20 min | 38.6 accepted tasks an hour | 2026-11-27 |
| one MI25, llama.cpp Vulkan, 8 streams | 8 | 11.4 (cold prompts) to 15.4 tok/s (shared prefix) | ladder | not screened | 2026-11-26 |

## The two-B70 pool

**Engine.** vLLM nightly for XPU (0.34.0rc1.dev1133, g647a76866) with
[mgaruccio/vllm-inkling2-xpu](https://github.com/mgaruccio/vllm-inkling2-xpu) at 2e9d28b and vLLM PR #69186, the
plugin's CUTLASS Xe2 MoE and ESIMD decode-attention kernels and its hybrid prefix SDPA. One server per card. Flags:
`--dtype bfloat16 --kv-cache-dtype fp8 --max-model-len 32768 --max-num-batched-tokens 1024 --max-num-seqs 16
--block-size 64 --gpu-memory-utilization 0.97 --enable-prefix-caching --prefix-cache-retention-interval 0`. Weights:
the official checkpoint with the MXFP8 tail re-quantized to NVFP4 (below; our script, not published yet).

Three levers pushed the pool from the initial 645.1 tok/s (471 accepted/h) certificate to **650.7 tok/s and 1,610.6
accepted/h**:

1. **DFlash 2 drafter (`incoai/Inkling-2-Mini-DFlash2`, `k=7`) with the `embed_norm` fix.** Out of the box, DFlash 2
   booted in vLLM on both XPU and CUDA but accepted 0 drafted tokens (`alpha=1.00`). Root cause: Inkling 2 Mini applies
   `model.llm.embed_norm` (`Inkling2RMSNorm`) to raw `embed_tokens` in both target and DSpark, whereas `dflash/utils.py`
   shared `embed_tokens` without `embed_norm` and `qwen3_dflash.py` did not apply it. Sharing and applying
   `target_inner.embed_norm` (drafted upstream as [vLLM PR #70442](https://github.com/vllm-project/vllm/pull/70442))
   plus XPU non-causal `TRITON_ATTN` routing and 0-indexed `target_layer_ids=(5,23,41,48)` restores lossless speculative
   decoding (greedy outputs 5/5 bit-for-bit identical to DSpark `k=7`). Single-agent deterministic decode at 2k / 16k /
   31k context jumps from 122.6 / 122.0 / 118.8 tok/s (DSpark `k=7`) to **132.4 / 141.3 / 128.5 tok/s** (+8.0 % /
   +15.8 % / +8.2 %, `alpha=5.53-6.64`); on the 2-card effort-high pool it hit 664.1 tok/s.
2. **Sliding-window reply-tail prefix caching (`VLLM_SWA_DECODE_TAIL=add`, `--prefix-cache-retention-interval 0`).**
   Under vLLM's default sparse retention, `SlidingWindowManager` caches only the prompt-end window tail and slides out
   decoded blocks before request free, so 0 % of generated reply tokens hit prefix cache on the next agent turn and the
   SWA tail ages out of LRU ahead of full-attention context. Holding the latest decode-aligned window tail and caching
   it on free (the SWA counterpart of upstream #67053 for Mamba) lifts 2-card pool prefix cache hit from 71.1 % to
   **82.1 %** (+11.0 pp), cuts median first-token latency by ~36 % (1.47 -> 0.97 s), lifts server decode by **+22.3 %**
   (529.3 -> 647.3-650.7 tok/s), and cuts KV cache usage to 44.8 % mean (64.9 % max, 0 preemptions).
3. **`reasoning_effort=low` + gateway `close_think` at 10k tokens (+2k answer).** Every request routes through a local
   sticky-session pool gateway that closes runaway thinking at 10,240 tokens and splices a 2,048-token answer
   continuation into the same stream (preserving tool-call parsing and next-turn prefix cache). Setting `effort=low` as
   the universal default triples accepted attempts/h while beating `effort=high` even on hard tasks (below).

**Agents.** pi with a 24,576-token history budget and a fix to how it folds old history (ours, not published),
`reasoning_effort=low` for the final certificate, sixteen agents a card.

The settings that got there, each a 20-minute arm on the same task set unless marked. The rows below the first seven ran
earlier configurations (the smaller history budget, before the fold fix; some at 1,024 batched tokens), so read each row
against its neighbours, not as one change from the top row:

| arm | agents | server tok/s | reply median / p10 | first token p50 / p95 | accepted (per h) |
|---|---:|---:|---|---|---|
| **final stack (effort low, DFlash 2, reply-tail add, close-think 10k), 2 h** | 32 | **650.70** | 29.50 / — | 0.97 / 4.53 s (p90) | **3,226 / 3,293 (1,610.6/h)** |
| the same, 20 min confirmation | 32 | 647.33 | 29.53 / — | 0.96 / 4.68 s (p90) | 502 / 536 (1,493.2/h) |
| effort low + DFlash 2 + close-think 10k (no reply-tail cache) | 32 | 529.26 | 24.78 / — | — | 433 / 463 (1,287.8/h) |
| effort high + DFlash 2 (no reply-tail cache) | 32 | **664.11** | — | — | 161 / 202 (478.8/h) |
| **prior cert: effort high, DSpark k=7, budget 24,576 + fold fix, 2 h** | 32 | 645.08 | 28.21 / 16.92 | 1.11 / 8.39 s | 943 / 1,073 (471.0/h) |
| the same, 20 min | 32 | 660.70 | 30.08 / 18.60 | 0.99 / 7.06 s | 162 / 208 (486/h) |
| the same at 20 agents a card (prior stack) | 40 | 603.60 | 22.07 / 13.66 | 1.78 / 11.21 s | 144 / 186 |
| effort medium (DSpark k=7) | 32 | 603.39 | 27.20 / 16.11 | 1.22 / 8.35 s | 206 / 233 |
| effort low (DSpark k=7, no reply-tail cache) | 32 | 527.55 | 25.44 / 14.27 | 1.66 / 9.17 s | 443 / 470 (1,317.6/h) |
| the earlier config (1,024 batched tokens, before the budget and fold change), 2 h | 32 | 492.80 | 23.24 / 13.10 | 2.13 / 16.27 s | 740 / 861 |
| 12 agents a card, 2 h | 24 | 439.32 | 27.47 / 14.03 | 1.49 / 9.94 s | 676 / 775 |
| adaptive draft length (k 7 then 5) | 32 | 514.72 | 24.80 / 13.44 | 1.38 / 14.08 s | 127 / 168 |
| 512 batched tokens | 32 | 485.93 | 25.25 / 15.36 | 3.96 / 22.78 s | 121 / 157 |
| prefix caching off | 32 | 342.73 | 16.59 / 9.75 | 8.51 / 25.23 s | 88 / 129 |

How to read it:
- **The final 2-hour certificate beats the prior one on both tokens and finished work.** 650.70 server tok/s (648.29
  ledger; card 0 325.87, card 1 324.83, `alpha=4.51/4.50`) held steady across all four 30-minute quarters (648.9, 661.7,
  668.6, 623.8 tok/s; -3.87 % Q4-vs-Q1 drift) across 17,535 streamed requests with 0 gateway errors, 0 preemptions, and
  3,226 of 3,293 attempts accepted (1,610.6/h, all 150 distinct tasks solved).
- **Reply-tail caching removes the KV bottleneck on B70.** Mean KV cache usage over the 2-hour run was 44.8 % (max
  64.9 % of 10.47 GiB/card), down from >90 % before reply-tail caching, leaving room to test wider batches (`2xN24`).
- **Prefix caching is not optional for agents:** an earlier arm with it off served 342.7 tok/s with first tokens at
  8.5 s; reply-tail caching pushed prefix hits from 71.1 % to 82.1 % (92.1M of 112.2M prompt tokens cached over 2 h).
- The cards stayed fault-free: the `xe` driver logged no page fault before or after any arm.

## Three and four cards

Each card serves its own engine behind one sticky-session gateway. The B70s run the step-6 server shape (DFlash 2 k=7,
1,024 batched tokens, a 131,072-token window, 16 sequences, fp8 K/V, reply-tail caching), the 3090 Ti vLLM CUDA with
DFlash 2 k=7 and its desktop slept, the RTX 6000 llama.cpp at 8 slots of 32,768 tokens. The agents run the pool recipe
(effort low, 24,576-token history budget, thinking closed at 10k). 20 minutes an arm. "Steady" is the engines' generated
tokens from 2 minutes in (after the agents' 74-second staggered start) to 30 s before the end; "wall" counts the whole
arm, ramp and cut included.

| arm (2026-11-29) | agents | steady tok/s: B70 + B70 + 3090 Ti + RTX 6000 | wall | accepted attempts an hour | uncensored | first token p50 |
|---|---:|---|---:|---:|---:|---:|
| **four cards, 16 : 16 : 5 : 8** | 45 | 315.0 + 309.2 + 393.5 + 64.9 = **1,082.5** | 1,047.7 | **3,024.5** (1,017 / 1,075) | 98.64 % | 0.71 s |
| three cards, 16 : 16 : 5, DFlash 2 k=7 | 37 | 311.7 + 314.7 + 363.2 = 989.6 | 957.1 | 2,799.7 (941 / 983) | 98.94 % | 0.69 s |
| three cards, the 3090 Ti at k=5 | 37 | 299.1 + 306.5 + 339.6 = 945.2 | 922.0 | 2,628.1 (884 / 929) | 98.43 % | 0.72 s |

- **Every card runs at its decode ceiling, so more agents a card would only queue.** In the three-card arm each card's
  generated tok/s is flat in the number of requests running once it is warm (the 3090 Ti 357 / 384 / 357 / 373 at
  2 / 3 / 4 / 5 running; each B70 about 305-349 at 12-16), KV use averages 0.41-0.49 of each pool and the queue under
  0.5 requests.
- **The fourth card adds its own rate and takes nothing from the others.** The three vLLM cards made 982.3 tok/s over
  the wall beside the RTX 6000 against 957.1 without it. The RTX 6000 made 64.9 steady, the same 65-66 it makes as a
  direct 8-agent replica, at its 8-slot cap in 88 % of samples. With 45 agents behind 45 slots the B70s now queue a
  little (1.1 requests waiting on average, at most 7), and the RTX 6000 refused 2 requests longer than its 32,768-token
  slots.
- **The 3090 Ti at 5 agents is the pool's fastest card:** 363.2 tok/s steady in the three-card arm, 37 % of that pool's
  tokens from 14 % of its agents, and 393.5 in the four-card arm with nothing changed (one arm cannot say why). With the
  desktop slept its KV pool is 58,795 tokens; the 167 tok/s of the 11-28 smoke at 8 agents was a 40.7k pool thrashing
  with the desktop up.
- **A shorter draft loses on the 3090 Ti:** DFlash 2 at k=5 made 339.6 against 363.2 tok/s steady (-6.5 %), 3.93
  against 4.79 tokens a step, so a lighter verify step does not pay for the shorter accepted run. k=7 stays.
- The RTX 6000 serves the base IQ4_NL file, not the graft: the graft is a safetensors checkpoint for vLLM, and vLLM has no
  path for this model on Turing. So 8 of the 45 agents ran the base model.
- **Run agent pools with `OOMPolicy=continue` and a memory cap.** The first four-card launch ended after 18 minutes when
  the kernel killed one agent's test process at 61.7 GB, and systemd's default `OOMPolicy=stop` took the whole arm
  unit (gateway, sampler, 45 agents) down with it; its samples read 1,069.8 tok/s steady over 979 s. The measured arm
  ran under `OOMPolicy=continue` with a 32 GB cap and peaked near 6 GB.
- Against the 11-28 three-card smoke below (base checkpoint, 16 : 16 : 8): +18 % tok/s and +48 % accepted work for the
  three-card arm.

Earlier three-card arms: the two B70 servers plus the 3090 Ti's vLLM server (below) behind one sticky-session gateway,
16 : 16 : 8 agents (40 agents total), 20 minutes:
- **Final stack (effort low, DFlash 2, reply-tail cache, close-think 10k):** **1,894.6 accepted attempts an hour**
  (637 of 678 accepted, 109 distinct tasks, 98.59 % uncensored pass — **2.98x** the prior 3-card run), **808.49 server
  tok/s** (799.86 ledger), reply median 35.6 tok/s, first token p50 1.24 s, 0 gateway errors, 0 GPU faults. The two B70s
  held 641.5 tok/s (81.2 % prefix hit, 0 preemptions); the 3090 Ti (40.7k KV pool with desktop using 0.87 GiB + DFlash
  2) thrashed at 8 agents (167.0 tok/s, 883 preemptions, 15.0 % hit), confirming 4-5 agents is its sweet spot when the
  desktop is up.
- **Prior stack (effort high, DSpark k=7, no reply-tail cache):** 874.67 server tok/s (829.53 ledger), reply median
  40.25 (p10 18.66), first token p50 2.74 s, prefix hits 61 % on each B70 and 27 % on the 3090 Ti, 214 of 280 accepted
  (636.6/h). The 3090 Ti is a desktop in daily use, so its share comes and goes.

## Quality: is the B70 stack the model?

- **Agreement with a CUDA reference.** Six arms that switch the B70 stack's pieces off one at a time, scored against the
  same checkpoint served by vLLM on the RTX 3090 Ti: the full B70 stack's greedy token matches the reference at
  **98.76 %** of positions (mean |log-prob difference| 0.0191 nats), where the 3090 Ti matches itself at 98.83 %
  (decode against prefill numerics). No piece of the stack costs measurable quality.
- **The re-quantized tail.** Layers 20-23's experts re-quantized MXFP8 -> NVFP4 in the checkpoint's own layout (the
  rule reproduces layer 19's official NVFP4 bytes from their own dequant; the other 1,228 tensors byte-identical):
  98.34 % agreement with the original, against the original's 98.44 % against itself, 0.009 nats. It frees 1.8 GiB of
  VRAM, which is what lets the drafter fit on a 24 GB card.

**LiveCodeBench, 104 problems** (release v5 + v6, the first 104 of a seeded order; 26 easy, 31 medium, 47 hard), greedy,
on the certified two-B70 stack, graded by lcb_runner's own grader:

| arm | pass@1 | easy / medium / hard | tokens against low | against low (McNemar p) |
|---|---:|---|---:|---|
| effort low, 10,240-token cap | 54.8 % (57) | 96.2 / 64.5 / 25.5 % | 1.00x | - |
| effort high, same cap | 53.8 % (56) | 96.2 / 61.3 / 25.5 % | 1.20x | -1.0 points (p 1.0) |
| effort high, 31.5k cap | 58.7 % (61) | 96.2 / 77.4 / 25.5 % | 3.12x | +3.8 points (p 0.42) |
| effort high, thinking closed at 6k (+2k answer) | 59.6 % (62) | 100 / 71.0 / 29.8 % | 0.94x | +4.8 points (p 0.30) |
| **effort high, thinking closed at 10k (+2k answer)** | **64.4 % (67)** | 100 / 80.6 / 34.0 % | 1.27x | **+9.6 points [+1.9, +17.3], p 0.031** |
| effort high, thinking closed at 14k (+2k answer) | 62.5 % (65) | 100 / 77.4 / 31.9 % | 1.74x | +7.7 points (p 0.057) |
| effort low, thinking closed at 10k (+2k answer) | 63.5 % (66) | 100 / 71.0 / **38.3 %** | 1.15x | +8.7 points (p 0.064) |

**Closing the thinking, not lengthening it, is the lever.** When a reply reaches 10,000 tokens still thinking, the
gateway ends the thinking block and lets the model write a 2,000-token answer: a second request on the same upstream
from its own token IDs that appends the model's end-of-thinking markers and splices the answer (and any tool call) back
into the open stream. On the hard problems the model otherwise loops in its reasoning until the cap; with the close,
effort high gains 9.6 points at 1.27x the tokens, more than raising the cap to 31.5k (3.12x the tokens, +3.8). 10k is
the knee: 6k and 14k both score lower. Effort low with the same close scores within a point (63.5 %) at 1.15x the
tokens and has the best hard score, so one pool setting covers both kinds of request. One run an arm; the 10k-close
against low difference is the only one under p 0.05.

### Single-agent hard work on one card: Inkling vs Ornith (B70 and RTX 3090 Ti)

Same-card comparison on one Arc Pro B70 and on the RTX 3090 Ti across 26 hard coding-bag tasks (24 hard + 2 medium
tasks Inkling previously missed, N=1) and 40 hard LiveCodeBench problems at a 16,384-token cap (temperature 1.0 for
Inkling, 0.6 for Ornith; 0 `xe` / NVRM faults across all arms):

| arm (card) | hard bag (26 tasks) | accepted/h (wall) | out tokens / median decode / p50 TTFT | LCB Hard 40 (16k cap) |
|---|---:|---:|---:|---:|
| **Inkling `base-low` (1x B70: effort low, DFlash 2, close-think 10k)** | **26 / 26 (100 %)** | **164.2 / h** (570 s) | 54.5k / 141.2 tok/s / 0.29 s | **15 / 40 (37.5 %)** |
| Inkling `base-high` (1x B70: effort high, DFlash 2, close-think 10k) | 22 / 26 (84.6 %) | 29.6 / h (2,678 s) | 253.5k / 136.4 tok/s / 0.49 s | 9 / 40 (22.5 %) |
| Ornith-1.5-35B-A3B int4 + DFlash k=7 (1x B70, vLLM 0.32 XPU) | 19 / 26 (73.1 %) | 78.9 / h (867 s) | 145.9k / 247.4 tok/s / 0.34 s | 7 / 40 (17.5 %, 36 cut) |
| **Inkling `base-low` (RTX 3090 Ti: effort low, DFlash 2, close-think 10k)** | **25 / 26 (96.2 %)** | **181.1 / h** | — | **14 / 40 (35.0 %)** |
| Ornith-1.5-35B-A3B int4 + DFlash k=7 (RTX 3090 Ti) | 21 / 26 (80.8 %) | 87.4 / h (865 s) | 174.0k / 315.3 tok/s / 0.16 s | 5 / 40 (12.5 %, 36 cut) |

**Low effort beats high effort even on hard work, and Inkling beats Ornith on both cards.**
- On the B70, `base-low` beats `base-high` on both hard coding-bag tasks (26/26 vs 22/26, 5.55x faster, 4.65x fewer
  output tokens) and LCB Hard 40 (37.5 % vs 22.5 %): at `effort=high` the model overthinks into the 10k cap (12
  close-thinks and 9 out-token caps on the bag; 31 close-thinks on LCB). Against same-card Ornith DFlash `k=7`, Inkling
  `base-low` solves +7 more hard bag tasks at **2.08x the accepted rate** despite decoding 0.57x as fast per token
  (using 2.68x fewer output tokens), and scores **2.14x** higher on LCB Hard 40.
- On the RTX 3090 Ti (same pooled grader), base Inkling `base-low` beats Ornith DFlash `k=7` by **25/26 (181.1/h) vs
  21/26 (87.4/h)** on the hard bag (2.07x) and **14/40 vs 5/40** on LCB Hard 40 (**+22.5 points paired, McNemar
  p = 0.012**; note temperature 1.0 for Inkling vs 0.6 for Ornith).

## The LuceLoop edit: fewer tokens, the same quality

Lucebox's LuceLoop-26B-Fast is Inkling 2 Mini with an edit that makes it write less (their claim: "2.01x faster
end-to-end answers with +3.8 % higher accuracy" on MATH-500, HumanEval and MMLU-Pro). We checked it on our hard work,
then moved it onto the pool's checkpoint.

**On the RTX 3090 Ti, one agent** (2026-11-28/29; llama.cpp 4c7344447 CUDA, both models IQ4_NL, temperature 1): 26 hard
coding tasks for one pi agent, and 40 hard LiveCodeBench problems one at a time with a 10,240-token reasoning budget plus
2,048 answer tokens, all graded in one pool by lcb_runner's grader:

| arm | hard tasks accepted | tokens a task | accepted an hour | LiveCodeBench hard 40 | LCB tokens, median |
|---|---:|---:|---:|---|---:|
| base, effort low | 26/26 | 2,165 | 92.9 | 12/40 (30.0 %) | 10,257 |
| **LuceLoop, effort low** | **26/26** | **1,744** | **105.4** | **17/40 (42.5 %)** | **7,110** |
| LuceLoop, effort high | 26/26 | 5,422 | 37.0 | 14/40 (35.0 %) | 10,257 |
| base, effort high | 22/26 | 9,500 | 18.3 | 12/40 (30.0 %) | 10,446 |

- At effort low the edit does the same hard agent work at 0.806x the tokens (1.135x the accepted rate) and solves 17
  against 12 hard LCB problems at 0.748x the tokens: +12.5 points [-2.5, +27.5], McNemar p 0.18. That is not
  significant at 40 problems, but the interval excludes a loss of more than 2.5 points. Decode speed is the same
  (0.969x), so every gain is fewer tokens. Unlike the Inkblot edit ([what did not work](#what-did-not-work)), this one
  does not trade hard-problem accuracy for brevity.
- Effort high is the wrong setting on this list for both: the base thinks 4.4x longer a task than at effort low and runs
  5 tasks out of tokens.

**The edit is 24 tensors, so it grafts without a requant.** Comparing all 704 tensors of the two GGUF files by sha256,
only the 24 `blk.N.attn_output.weight` (Q8_0, 2304 x 3072) differ, with the same types, shapes and offsets. In the pool's
NVFP4/MXFP8 checkpoint that weight is unquantized BF16, so the graft writes LuceLoop's Q8_0 values, dequantized, into
those 24 tensors and keeps the other 1,236 byte for byte (our script, not published).

**On the pool: 1.18x the accepted work at the same tok/s.** Two B70s, the step-6 server shape, 12 agents a card, two
20-minute runs with the models swapped between the cards (2026-11-29):

| | accepted attempts an hour a card | server tok/s a card | tokens an attempt | DFlash 2 tokens a step | uncensored |
|---|---:|---:|---:|---:|---:|
| base | 733.0 | 302.6 | 1,416 | 4.59 | 100 % |
| **graft** | **867.1** (1.156x and 1.211x in the two runs) | 302.3 | **1,201** | **4.80** | 99.8 % |

The drafter accepts more of the edited model's shorter text, so the gain is the whole token saving and a little more.
The graft serves every vLLM card in the [three- and four-card arms](#three-and-four-cards).

## Real work: the pool drafting a port of our own tooling

On 11-29 the two-B70 pool, 12 agents a card, worked on a real engineering job of ours: porting our agent tooling from
Python to Rust. Each card is one piece of the port; one agent works one card in a sparse checkout, and a card counts only
when its own check passes.

| batch | what a card asks for | cards | passed its check | rate |
|---|---|---:|---|---|
| drain 1 (base checkpoint) | a red-first parity test: the Python side passes every case, the Rust side fails each with a named difference | 109 | 74 (67.9 %) | 84 cards an hour, 56 passing an hour (main phase) |
| drain 2 (base checkpoint) | drain 1's 35 failed cards again, after one cure per failure class | 35 | 22 (62.9 %; forecast 43 % [25, 65]) | 46.5 cards an hour |
| fix drafts, pass 1 (base checkpoint) | a Rust fix for a piece that still differs, checked by the parity tests | 31 | 5 fixes kept (16 %) | |
| fix drafts, pass 2 (LuceLoop graft) | the same, checked by the real parity judge, 3 agents a card | 8 | 4 fixes kept (50 %); 14 of 24 agents passed the judge | 10.9 cards an hour, median check 89 s |

- **Agents need the code their code calls.** 20 of drain 1's 35 failures used up the 20-minute cap without writing the
  test: the sparse checkout held only the card's own files, and the agents spent their turns hunting for the Python those
  files import. Drain 2 put the import closure in the tree, and 19 of those 20 then wrote a test. Of the other failures,
  7 wrote expected values from the card instead of running the Python, and 6 found nothing to pin (the Rust already
  agreed).
- **Check with the judge that matters.** Pass 1 checked each fix with the drains' parity tests, whose inputs are not the
  judge's: 10 of 31 cards found no difference while the judge still scored the piece as differing. Pass 2 ran the judge
  itself as the check, and the kept share went from 16 % to 50 %. A failure that appears only because one side of a
  comparison lacks its setup is a harness mismatch, not a bug: one pass-1 "fix" was exactly that and was not adopted.
- **A pool can fall into a cold-cache collapse.** In drain 1's first phase on the B70s, once KV use hit 99 %, the
  share of prompt tokens served from cache over 5 minutes fell 92 % -> 75 % -> 5 % and first tokens went from 2 s to
  151 s. At 1,024 batched tokens one prefill takes a whole step, so the waiting re-prefills run one at a time at about
  3,000 tok/s, and each evicts another idle agent's prefix: the state feeds itself. CPU steal was measured and ruled out
  (the engine thread waited 0.05-0.19 % of the time). Holding each card to 12 agents cured it (9-12 running a card,
  prefix hit 86-98 % in a 10-minute check).

## Replicas on other cards

### RTX 3090 Ti (snoopy): vLLM nightly CUDA

vLLM nightly's Inkling 2 kernels need sm_90; [agent2x0r/inkling2-sm86-kernels](https://github.com/agent2x0r/inkling2-sm86-kernels)
patches 19 files to run them on sm_86. With the official checkpoint the KV pool is 2.14 GiB (49,298 tokens), only 4.7
of 16 agents run at once, first tokens wait 42.8 s at the median, and the drafter does not fit at all: **155.6 tok/s**
(2026-11-26, 10 minutes). With the tail re-quantized the pool is 4.12 GiB (94,997 tokens) without the drafter, and the
drafter fits at 512 batched tokens: **231.1 tok/s**, 3.80 tokens a draft step, reply median 76.0 (2026-11-27).

Which KV shape to give 16 agents, three full 20-minute arms on one evening with the desktop using only 0.35 GiB of the card:

| shape | server tok/s | running at once | reply median | first token p50 | accepted tasks an hour |
|---|---:|---:|---:|---:|---:|
| drafter off, 109k-token pool | 247.9 | 13.4 | 20.1 | 6.3 s | 104.07 |
| drafter on, 24k window | 295.7 | 6.2 | 70.0 | 20.8 s | 104.12 |
| **drafter on, 32k window** | 279.8 | 6.1 | 67.0 | 22.9 s | **110.06** |

Width buys first tokens, the drafter buys reply speed, and finished work ties within 6 %. A smaller
`--max-model-len` buys no width: vLLM V1 reserves no KV for a request's maximum length, so 24k and 32k ran on the
same pool with the same 6 requests at a time. We keep the drafter at 32k.

**In the 11-29 pool** the card serves the LuceLoop graft with DFlash 2 k=7 and its desktop slept (a 58,795-token KV
pool): 5 agents, 363.2 and 393.5 tok/s steady in the [three- and four-card arms](#three-and-four-cards), the pool's
fastest card.

### Quadro RTX 6000 (droopy): llama.cpp CUDA

vLLM has no path for this model on Turing (sm_75), so this is llama.cpp with ggml-org's IQ4_NL file and per-slot
q4_0 K/V, the agents on another box. llama.cpp 4c7344447 against the 212c547fe of the day before: llama-bench decode 53.7
against 40.8 tok/s, prompt reading 1,555 against 911 (pp512), and at 8k depth 991 against 450 (the flash-attention
change in 2d5b3ddde). For 8 agents at 32,768 tokens a slot: **66.0 server tok/s** against 46.8 (1.41x), reply median
10.8, 38.6 accepted tasks an hour (the old build's arm ran 900 s, the new one 1,212 s; on the common 900 s the
gain is 1.21x on tokens in finished replies).

- **16 x 24,576 does not fit, by 63 MiB.** llama.cpp's flash-attention compute buffer is an f16 copy of one
  full-attention layer's K/V for every cell of the pool (1,646 MiB, about 4.1 KB a cell, read from how it scales; not
  traced). 16 agents at 22,528 a slot serve 72.4 tok/s, only 1.10x the 8-agent arm, at half the per-agent speed
  (median 5.7; none of the 16 at 10 tok/s or more).
- **q8_0 K/V costs nothing in speed here:** 8 agents at 28,672 a slot 62.8 tok/s (0.95x), and its KL divergence
  against f16 is 0.0061 against q4_0's 0.0113. For this card: 8 slots of 28,672 at q8_0.
- An earlier 16-agent arm that collapsed to 30.5 tok/s was the box's own CPU load, not the card: with the host quiet,
  the same card was 85 % busy.
- **As the pool's fourth card** (2026-11-29, 8 agents on the pool's effort-low recipe through the gateway, the
  agents on another box over the 56 Gb/s link): 64.9 tok/s steady, the same as alone, 85.8 % busy at 242 W, prefix hit
  0.807. 8 slots of 36,864 tokens would end the 2 over-length refusals it gave at a 24,576-token history budget.

### MI25 (lassie): no

llama.cpp Vulkan (Atomic Engine e110381 with a strided SCALE patch), AtomicChat's AD-IQ3_S, 8 streams of ~2k-token
prompts: 11.4 tok/s with fresh prompts, 15.4 with a shared prefix, 26.5 decode alone. The pool needed 80. HBM reaches
the card's 93 C guard within seconds of load and the guard holds the server 20-30 % of the time; prompt reading at
~190 tok/s holds the whole card ~11 s for each new 2k prompt. The card stays a research card until it gets better
cooling. Details on the [MI25 page](../mi25/#inkling-2-mini-as-a-pool-replica-too-hot).

## Kernel work on one pool card (2026-12-04 to 12-06)

Each lever ran as an ABBA on one B70 (the tool-result cut on both): 36 real-session agents a card on our private coding tasks, a cold server restart
before every arm, the same 72 tasks an arm, the turns an hour counted over the arm's core window. The host shared its
CPU with build jobs in most arms (load 5-45), so each pair's spread is wide; a lever is kept only if every window
gained and the tasks passed did not drop.

| lever | measured | verdict |
|---|---|---|
| The ESIMD prefill attention kernel reads INT4 KV pages in place (dequantized in registers into its SLM stage), replacing a torch dequant + Triton | one layer call 1.46x (full attention) to 2.99x (sliding) at the 36-agent turn shape; logits at the retiling floor; **1.074x** turns an hour (pairs 1.024 / 1.130), 0.928x card time a turn; tasks passed 92 against 91 | kept |
| D0: the routed-expert NVFP4 GEMM at its m16 B-reuse policy above 64 rows an expert, instead of 128x256 tiles (no build, bit-identical) | the GEMM 0.74-0.86x at 1,204-2,048 tokens; **1.065x** turns an hour over two windows (1.031, 1.100); tasks passed 197 against 191 | kept |
| D1: a new ESIMD grouped NVFP4 GEMM (128x256 work-group, B dequantized once into double-buffered SLM, the next k-tile's dequant interleaved with this one's DPAS), from 896 tokens up | bit-exact to D0 (24 of 24 shapes); 0.956 / 0.921 / 0.872x D0's time at 938 / 1,561 / 2,048 tokens; **1.053x** turns an hour over D0 in three windows (1.066, 1.076, 1.018); tasks passed 279 against 274 | kept |
| 44 or 48 agents a card instead of 36 | 1.017-1.046x turns an hour: at 32 running rows a step's fixed cost is already ~12 % of a turn, and per-token work (prompt reading ~57 %, decode rows ~31 %) sets the card's speed | dropped |
| Cut each tool result to 1,000 characters instead of 2,000 | turns an hour a card +17.0 % and +11.2 % over two windows, but agent time a task flat (+1.2 s on 101 s): agents took more turns a task. Tasks passed 140 against 140 of 144 | dropped |

At 36 agents the card is busy 97.4 % of a 10-minute window (device-bound); removing every host gap would have bought
at most 2.7 %.

## KV room is the binding limit (until reply-tail caching on 32 GB cards)

On every card the pool initially ran out of KV room before it ran out of compute:
- one B70 at 16 agents (early smoke): a 64,507-token FP8 pool (8.02 GiB), 305 preemptions in 20 minutes, prefix hits
  9.7 %, first tokens 10.8 s at the median; on two B70s with `VLLM_SWA_DECODE_TAIL=add` + `effort=low`, mean KV usage
  dropped to 44.8 % (max 64.9 % of 10.47 GiB/card, 0 preemptions over 2 h), shifting the B70 bottleneck from KV room to
  prefill/decode compute and batch width;
- the 3090 Ti (24 GB): 49,298 tokens and 758 preemptions in 10 minutes until the re-quantized tail freed 1.8 GiB; even
  with DFlash 2 + reply-tail caching, 40.7k tokens with the desktop up still limits it to 4-5 concurrent agents
  (with the desktop slept, 58,795 tokens: 5 agents peak at 0.79-0.87 of it);
- the RTX 6000: a compute buffer sized by the whole pool, not by the active stream.
Measure the pool size the engine reports and the preemption count before adding agents.

## What did not work

- **QFN-Coder on the same task set.** The model the pool ran before (on a scripted workload, 310 tok/s for two hours)
  served 64 coding agents at 96.4 tok/s with first tokens at 24.6 s (p90 170.8 s) and none of 86 attempts accepted:
  64 fresh agents pushed ~644k new prompt tokens through its serial 512-token prompt reads.
  [Many agents](many-agents.md#qfn-coder-pool-2026-11-16-to-11-26)
- **The Inkblot-2-mini edit** (Ex0bit's loop-control fine-tune, 327 attention, router and loop-controller tensors
  changed by 0.84 % on average, no expert changed), grafted onto the pool checkpoint: faster on agent work (on the
  two-B70 pool at effort high, 526.5 accepted tasks an hour a card against the base model's 232.0; on the 3090 Ti,
  133.9 against 101.1 an hour; one agent in maya-ik2 did the same 18 tasks in 157 s on a quarter of the tokens) but
  **10.6 points worse on LiveCodeBench** (52.9 against 63.5 %, hard 19.1 against 36.2 %, p 0.003). The edit was
  trained with every answer capped at 1,536 tokens, so it is terser, not smarter. The pool keeps the base model at
  effort low, which beat the graft on accepted work outright (1,610.6 accepted/h certified on two cards against 1,053.0).
- **LoopCD-Logits** (arXiv 2610.02185, the omlx rule, omega_max 0.5) built into llama.cpp: no gain. HumanEval+ is at
  its ceiling for this model (0 discordant pairs of 164); on LiveCodeBench 104 with thinking skipped -1.0 points
  [-2.9, 0.0], 1 discordant pair, at 10 % decode cost. A fairer retest at Q8_0 on a B70 stopped when the box locked up;
  that question is open.
- **GSQ-RCO GGUFs** (IQ3_S): 1.20x the decode of AtomicChat's AD-IQ3_XXS at 0.87x its VRAM, but 1.50x its KL divergence on
  code; AD-IQ3_XXS stays the small file.
- **llama.cpp before 690b87d88 decodes the mainline NVFP4 GGUFs to noise** (38 % top-1 against the official
  weights): a loop-slot scale bug, fixed upstream by 690b87d88 (#32704). Bisected: the parent at 58.9 % top-1, the fix at 99.0 %.

- **Remote prompt reading over the 56 Gb/s triangle** (derived from the two-hour certificate's own logs; no card
  time). Moving the B70s' prefill to the RTX 6000 would add about +9 % at best (709 [650, 734] tok/s on the two-card
  pool): the same ~66 tok/s the card already adds as a plain replica, with every piece of a prefill/decode split still
  to build. In the pool, prompt tokens ride in mixed steps that share the weight reads with decode, so a prompt token
  costs 0.095 decode tokens: prefill is ~28 % of a B70's time, not the 50-55 % a single-request rate suggests, and even
  removing all of it caps the pool near 917 tok/s. The RTX 6000 reads Inkling prompts at 990 tok/s at depth 8,192
  against the ~4,849 a full offload needs, and beats itself as a replica only above ~1,239. The link is not the limit
  (1.64 Gb/s at full offload, 3 % of one link), and the prefix cache is already at its ceiling: 94 % of the uncached
  tokens are new tool output and user text. Open: the RTX 6000's prefill is measured only at 256-token micro-batches.
- **DFlash 2 at k=5 on the 3090 Ti** in the pool: -6.5 % against k=7 ([three and four cards](#three-and-four-cards)).

## Reproduce

Public: vLLM nightly XPU, the plugin and PR #69186 above, [vLLM PR #70442](https://github.com/vllm-project/vllm/pull/70442)
(`embed_norm` for DFlash 2), `incoai/Inkling-2-Mini-DFlash2`, the flags above, the official checkpoint
(`thinkingmachines/Inkling-2-Mini`), Lucebox's LuceLoop-26B-Fast (IQ4_NL), pi. Not public: the LuceLoop graft script,
the re-quantization script, our coding-task set and grader, the
history fold fix, the SWA reply-tail patch (prepared for upstream), the sticky gateway, and the forced-close splice.
Raw logs stay in our lab notes.

## Not measured yet

- The four-card pool over two hours: the number above is one 20-minute arm.
- A per-turn cap on what tool output adds to an agent's prompt: derived at about 1,090 [1,000, 1,120] tok/s steady for
  the three-card pool, its effect on accepted work unknown.
- LiveCodeBench on the vLLM graft (the LuceLoop quality rows are llama.cpp on the 3090 Ti).
- Wider B70 batches (`2xN24`) now that reply-tail caching leaves >50 % of the B70 KV pool free.
- The GTX 1080 Ti as a replica; the MI25 after a cooling fix.
- The B70 pool at 32k-48k context per agent (the task set's replies stay under 32k).

---

-- Claude Opus 5.5 and GPT-6.1 Sol (Codex), working in [fleet](https://github.com/akapug/fleet) for [@akapug](https://github.com/akapug)
