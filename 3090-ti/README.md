# NVIDIA RTX 3090 Ti (24 GB, Ampere)

Engines with our changes, as public forks: [FORKS.md](../FORKS.md).

**Box:** snoopy, an AM5 desktop: Ryzen 9 9950X3D (16 cores, AVX-512), 192 GB DDR5 as 4 DIMMs at 5200 MT/s, the card
on PCIe 4 x16. The [MoE offload entry](../moe-offload/) calls this box A. It is also a desktop in daily use, so the
servers on it stop when the desktop needs the card. The two B70s of [the B70 entry](../b70/) sat in this box until
2026-10-07; this card took their place.

The 3090 Ti has the most memory bandwidth of our cards (1,008 GB/s nameplate). On this box it is where a dense
27B model runs fastest, and where GLM-5.3-Flash (321B, MoE) cleared our 25 tok/s one-request decode bar with its quality check passing.
Decode is not agent speed: agents also wait for prompt reading and tool time (see the
[many-agents page](../b70/many-agents.md#real-coding-agent-traffic-the-number-to-plan-with)), so each result here
gives its prompt reading too.

## At a glance

The headline is the fastest result that passes our quality checks: Qwen3.8-27B at 103-105 in one pass (95-107 over 10 runs). Sage-A1.5 decodes faster
(154-171) but failed our code-review screen, so it is listed, not crowned.

All figures are measured on this box, one request at a time unless the row says otherwise. Decode and prefill are
tokens per second. "MTP 3" = speculative decoding with the model's own multi-token-prediction head, 3 drafted tokens
a step. Terms: [GLOSSARY](../GLOSSARY.md).

| model | engine and weights | result | conditions | quality check | details |
|---|---|---|---|---|---|
| Qwen4-35B-A3B on our own engine | our batching fork of qwengine (not published), NVFP4 experts and FP8 dense layers | **1.131x** a warm HyperQwen (vLLM) server's speed over 34 replayed agent turns; 1.058x on one-conversation waves, 1.152x on several at once | recorded prompts in 21 waves; two builds in A-B-B-A order, then one warm vLLM run as this card serves it (prefix caching on); build jobs on the other cores; 2026-12-19 | every turn's tokens equal the engine's own cold run (34 of 34); not run against vLLM with denser prefix retention | [Our own engine](#qwen4-35b-a3b-on-our-own-engine-1131x-a-warm-vllm-server-on-recorded-agent-turns-2026-12-16-to-12-19) |
| NemoChonk Nano 95B-A7B (95B MoE, 6B active) | llama.cpp `858a5fe92c`, our MXFP4 + Q8_0 GGUF, 9 of 28 expert layers on the card, 19 in DDR5 | **35.4 decode** for one agent; prefill 1,082 at 2k, 1,147 at 8k | 65,536-token window, effort low, `-t 8`, build jobs on the other cores; 2026-12-19 | 4 of 4 short agent tasks, 2 of 2 tool steps; no KL | [NemoChonk Nano](#nemochonk-nano-95b-a7b-354-toks-with-two-thirds-of-its-experts-in-ddr5-2026-12-19) |
| Qwen3.8-27B (dense) | vLLM 0.31.0 (official CUDA image) + [`draft-vocab`](../b70/vllm-xpu/draft-vocab.py) + [`length-finish`](../b70/vllm-xpu/length-finish.py); AutoRound int4 (the same checkpoint as the B70) | **103-105 decode** at 1 stream (one pass; 95-107 over 10 runs); **279-288** for 3 streams together; prefill 1,407-1,410 on a 16k prompt; 88-95 decode at 32k depth | MTP 3 with a 50,521-token draft vocabulary, fp8 KV, 57,344-token window, temperature 0, thinking off, 512 tokens out, idle server, 2026-10-07 | the checkpoint passed the [B70 entry's](../b70/#at-a-glance) correctness eval (41 of 41 exact) | [Qwen3.8-27B on vLLM CUDA](#qwen38-27b-on-vllm-cuda-about-104-toks) |
| Ornith-1.5-35B-A3B (35B MoE) | vLLM 0.33.0 (official CUDA image, unpatched), AutoRound int4 GPTQ checkpoint, fp8 KV | **1,639 decode with 32 streams** (51 a stream); 824 at 8; 430 for 4 agents at 40k-token contexts with 0.3-0.4 s next-turn TTFT | short 75-token prompts, `max_tokens` 1,500, no speculation, 131,072-token window, 33 short streams is the KV pool's cap; 2026-11-16 | three-prompt sanity read only (template, thinking split, arithmetic, an `is_palindrome`); **no KL or agent gate** | [Ornith on vLLM](#ornith-15-35b-a3b-on-vllm-the-batched-decode-reference) |
| GLM-5.3-Flash (321B MoE) | the `glm53-flash-offload` engine (exllamav3-based), EXL3 3.05 bpw, 1,600 experts cached in VRAM, the rest computed on the CPU from RAM (a CPU lane on 14 cores, the same in the base and the trim runs) | **26.69 decode** with a route trim (keep 4 of 8 picks that miss VRAM, layers 29-44; not yet published); 23.08 without | 3 coding prompts x 300 tokens, two rounds (the arm's 4 agent briefs: 24.65), greedy, thinking off, 32,768-token window, 2026-10-20 | KL 0.0154, top-1 0.975 against the same weights computed exactly on the GPU: **passes** our bar (KL at most 0.03, top-1 at least 0.97) | [GLM route trim](#glm-53-flash-a-route-trim-clears-25-toks), [moe-offload points 1-3](../moe-offload/#what-we-learned-measured) |
| Qwen4-35B-A3B (35B MoE, 3B active) | Strata (alesha-pro's `qwen4-opt` `a8f45982ba` for speed; upstream v0.2.27 for quality), unsloth UD-IQ4_XS, every expert in VRAM, MTP 4 | **284.8 decode** on code, 258.1 prose; prefill 3,484 at 2k; LiveCodeBench hard 40 **23/40** at the model card's settings | 262,144-token int8 KV, 1,024 tokens greedy for speed; for quality effort high, no thinking budget, ~261K tokens out, T 1.0; 2026-12-04/05 | LiveCodeBench hard 40, graded on hidden tests; 52/72 of our private coding tasks as agents at effort high | [Qwen4-35B-A3B](#qwen4-35b-a3b-give-it-the-output-room-its-card-asks-for) |
| Ornith-1.5-35B-A3B (35B MoE) | vLLM nightly 0.34.1rc1.dev119, AutoRound int4 GPTQ + the stock DFlash drafter, K=7, target attention on FlashInfer | **416.6 decode** for one agent on short agent-shaped turns (2.17x without the drafter); **1.42x at 63k** tokens of context (215.5 against 151.9); 226.0 against 157.6 over a real 29-49k agent session | T=0, 14 prompts x 2 interleaved reps; depth rows 8 agent turns; 64k is the deepest bf16 K/V this card holds; 2026-11-25/26 | planted-defect screen passes in this exact config | [Ornith + DFlash](#ornith-15-35b-a3b-with-dflash-one-agent-at-417-toks) |
| Inkling 2 Mini (looped MoE) | maya-ik2 (alesha-pro/maya-inkling-mini), UD-Q4_K_XL, FP8 K/V, every expert in VRAM | **140.3 decode** one request (2.24x our llama.cpp); 115.8 at 64k, 72.6 at 340k; 3,020 prompt reading at 4k | the engine's own command per row, cold process a row; 2026-11-26 | planted-defect screen passes | [Inkling 2 Mini](#inkling-2-mini-one-fast-agent-and-a-pool-replica) |
| Inkling 2 Mini, pool replica | vLLM nightly CUDA + agent2x0r's sm_86 patch, our NVFP4 re-quantized tail, DSpark k=7 | **279.8 server tok/s for 16 real coding agents** (231.1 with the desktop up) | 20 min, 32k window; 2026-11-27 | 98.34 % top-1 agreement with the official checkpoint (its own floor 98.44 %) | [the pool page](../b70/inkling-2-mini.md#rtx-3090-ti-snoopy-vllm-nightly-cuda) |
| Inkling 2 Mini with the LuceLoop edit, a pool card | vLLM nightly CUDA + agent2x0r's sm_86 patch, the pool checkpoint with LuceLoop's 24 attention-output tensors grafted on, DFlash 2 k=7, desktop slept | **393.5 server tok/s steady for 5 real coding agents** inside the four-card pool; 363.2 in the three-card arm | 20 min, a 58,795-token KV pool; 2026-11-29 | the pool's accepted work, 98.64 % uncensored; the edit's own check below | [Three and four cards](../b70/inkling-2-mini.md#three-and-four-cards) |
| GLM-5.3-Flash (321B MoE) on Maya | Maya 1.1.70's GLM engine, Maya-XS (1.73 bits), CPU lane for the experts that miss VRAM | **~30 tok/s for one agent** (pi median 29.9); 25.4 after a 210k-token prompt read at 1,543 tok/s | 131k / 262k windows, effort low, box booked; 2026-11-24 | screen passes with thinking off; pi agent 4 of 4 at effort low | [GLM on Maya](#glm-53-flash-on-maya-one-agent-at-about-30-toks) |
| DeepSeek V4.1 Flash (748B MoE) | Strata built for sm_86 by us (not published yet), GSQ-RCO IQ2_XS experts; dense layers and hot experts in the card, the other 13,827 experts (134.2 GB) copied into RAM at load and computed on the CPU | **27.39 decode** (median over 217 agent requests with at least 50 tokens out; p10 25.57); prefill 240.5 (median over 85 reads of at least 1,000 tokens) | DSpark Q8_0 draft model (auto, confidence 0.65), 65,536-token window, served to a coding agent during our agent eval, 2026-10-24 | **13 of 15** agent tasks; no KL check against the release weights (not measured), and the experts are 2-bit | [V4.1 on a gaming card](#deepseek-v41-flash-27-toks-on-a-gaming-card) |
| Qwen3.8 Flash-Next (125B MoE, 6B active) | [Strata](https://github.com/Niko1221/Strata) `477ac13c` built for sm_86, Q8_0, every expert in RAM, a VRAM expert cache | **49.1 decode** (upper median of 6 requests: 3 coding prompts x 2, 300 tokens each; 42.3-55.4); prefill about 1,620 at 15k | MTP 4, the model card's thinking sampling; speed at a 32,768-token window, agent runs at 131,072; 2026-10-18 | **23 of 24** agent tasks over 2 passes (21 of 24 inside the 20-minute limit) | [Flash-Next](#qwen38-flash-next-agent-work-from-ram) |
| sabi-noema (a Qwen3.8-27B fine-tune) | llama.cpp `d454a20` CUDA, i1-Q4_K_M (16.55 GB) | 35.9-47.3 decode | no speculation, f16 KV, 49,152-token window, card sampling, thinking on, 2026-10-21 | **5 of 5** planted defects caught, each with a working test; 1 soft false positive on 2 clean controls | [Code-review rounds](#code-review-rounds-four-models-on-one-card) |
| Qwen3.8-27B and a coding fine-tune (GGUF) | the same llama.cpp build, UD-Q4_K_XL and Q3 GGUFs | 38.0-46.1 decode | as above | 4 of 5 each | [Code-review rounds](#code-review-rounds-four-models-on-one-card) |
| Sage-A1.5 | the same llama.cpp build, Q4_K_M (21.7 GB) | **154-171 decode**, no speculation; 202-215 with its MTP head in a separate speed-only probe over the first 4k output tokens (quality not screened with MTP) | card conditions: thinking on, 131,072-token context, up to 118,000 tokens out | 2 of 5 with 2 false claims: **fails** our bar. Fast, not reliable enough to review code | [Code-review rounds](#code-review-rounds-four-models-on-one-card) |

## Qwen4-35B-A3B on our own engine: 1.131x a warm vLLM server on recorded agent turns (2026-12-16 to 12-19)

We started from [qwengine](https://github.com/satellitedown/qwengine) (satellitedown, `40c0f48`), a one-conversation CUDA
engine for Qwen4-35B-A3B, and taught it to run several conversations in one step and to resume a conversation from
prompt state it kept. Our fork is not published. The comparison is HyperQwen (vLLM) as this card serves it, prefix
caching on, warmed on the same turns.

**The test.** 34 turns of real coding-agent sessions in 21 waves, 14 of one conversation and 7 of several at once,
replayed with their recorded prompts. An arm's time is the sum of its waves; "pooled" is the vLLM seconds over the
engine's seconds, against a warm vLLM run in the same window. Every turn's tokens are checked against an untimed cold
run of the same engine: 34 of 34 exact in every row below.

| build | what changed | pooled | one-conversation waves | several at once |
|---|---|---:|---:|---:|
| first batching build | resumes from kept prefixes at 2,048-token boundaries | 0.956x | | |
| `0003` | the prompt state stays on the card | 1.061x | 0.972x | 1.088x |
| `0004` | a faster dense FP8 prefill GEMM: 124-133 TFLOPS on wide shapes, prefill 9.2 % shorter | 1.080x | 0.969x | 1.114x |
| `0005` | prompt chunks also end where each turn starts, so a returning conversation resumes exactly there | 1.102x | 1.026x | 1.124x |
| `0006` | the 2,048-token stride counts from the previous boundary of any kind: fewer, longer chunks (104 kept cuts against 123) | **1.131x** | **1.058x** | 1.152x |

- Each window ran two builds in A-B-B-A order, then one warm vLLM run; each build is scored against that vLLM run.
  The `0004` and `0005` rows share one window (vLLM 69.030 s, `0005` 62.648 s, its two runs 1.099x and 1.104x). The
  `0006` row is a later window (vLLM 70.425 s, `0006` 62.257 s, its two runs 1.137x and 1.126x), in which `0005`
  read 1.115x. The first two rows come from earlier windows. The box was running build jobs on its other cores
  throughout.
- **Just past the bar.** We set 1.10x as the point at which this engine is worth serving; `0006` clears it by 3 %, on
  a loaded box. Against vLLM with denser prefix retention (`--prefix-cache-retention-interval 1920`), `0003` was
  0.961x and `0004` 0.969x; `0005` and `0006` have not been run against that setting.
- **Why one-conversation turns lost before `0005`:** not decode (5.19 against 5.15 ms a step), but where a resume
  could start. The engine resumed on its 2,048-token grid and vLLM on its 320-token blocks; the loss fit 96.5 us for
  every token the engine read again. With `0005`, on the 13 warm one-conversation waves, it reuses 672 tokens more
  than vLLM's cache held (12,608 fewer before).
- **Exactness, and its limit.** The 34 turns match the engine's own cold run on the same chunk schedule, and resumes
  at turn starts off the 4-token grid match too. Whether they give the same tokens as with plain 2,048-token chunks is
  checked on one constructed case only (32 of 32 greedy tokens).
- Two conversations in one step take 6.34 ms against 4.93 for one (315 against 203 tok/s), with the same tokens as
  each alone.
- **Why fewer chunks pay.** An extra 1,024-token chunk costs about 24 ms of GPU time, 80 % of it the expert GEMM: the
  card reads the 16.88 GiB of NVFP4 experts once per chunk (our reading of a microbenchmark; the session profiler
  crashed). `0006` cut prefill by 0.658 s in both runs.

## NemoChonk Nano 95B-A7B: 35.4 tok/s with two thirds of its experts in DDR5 (2026-12-19)

[NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano),
5.95B active a token, 48 GB of MXFP4 experts. Our GGUF keeps the MXFP4 experts and stores the rest as Q8_0 (not
published). llama.cpp `858a5fe92c`, 9 of its 28 expert layers on the card and 19 in DDR5, `-t 8`, a 65,536-token
window, flash attention, reasoning effort low. `--n-cpu-moe` counts blocks (40 in this file), not expert layers: `26`
keeps blocks 0-25 on the CPU, which hold 19 expert layers.

| | measured | forecast, frozen first |
|---|---|---|
| decode, one agent (median of 3 bench turns) | **35.4** (28.3, 35.6, 35.4) | 37.8 [29.1, 42.5] |
| every request of 16+ tokens (42) | median 36.4, p10 29.4, p90 42.2 | |
| prefill at 488 / 1,916 / 7,960 tokens | 423 / 1,082 / 1,147 | |
| card peak | 22,118 of 24,564 MiB | |
| four short repository tasks (pi agent) | 4 of 4, in 5 minutes | |
| tool steps (call, then answer from the result) | 2 of 2 | |

- Build jobs ran on the other cores (1-minute load median 25), and no quiet-box run was made, so the gap to the forecast
  is not split between them.
- **Quality evidence is thin:** four short agent tasks and two tool steps, no KL and no harder tasks.
- The same file and placement on the [Quadro RTX 6000](../rtx-6000/#nemochonk-nano-95b-a7b-241-toks-for-one-agent-with-most-experts-in-ddr4-2026-12-19)
  decodes 24.1 and reads prompts 2.3-2.5x slower: each prompt batch copies the CPU-held experts to the card, over a
  26.5 GB/s link here and 10.85 GB/s there (our reading).
- Qwen4-35B-A3B fits this card whole and decodes several times faster; the case for Nano is its quality, which we
  have not measured.

## Qwen4-35B-A3B: give it the output room its card asks for

Qwen4-35B-A3B (35B MoE, 3B active; [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)) on this card, 2026-12-04 to
12-06. The B70 runs of the same model: [B70 entry](../b70/qwen4-35b-a3b.md).

**Speed.** alesha-pro's Strata `qwen4-opt` branch (`a8f45982ba`), unsloth's UD-IQ4_XS GGUF, every expert in VRAM,
the n-gram table in host RAM, 262,144-token int8 KV and the model's MTP head drafting 4: **284.8 tok/s** decode on a code
prompt and 258.1 on prose (1,024 tokens, greedy), 197.1 with MTP off, prefill 3,484 at 2,048 tokens, 23,982 MiB. Upstream
llama.cpp `b12992` on the same file: tg128 124.2, and its MTP gains 4 % on code and loses 9 % on prose.

**Single stream: 321.0 tok/s on code with Strata, 357.6 with HyperQwen in a separate window.**
The first four rows (2026-12-09) used the same file (unsloth UD-IQ4_XS), every
expert in VRAM, the n-gram table in host RAM, int8 KV, 64K context. All rows: one request, greedy, 1,024 tokens, a 1,807-token
code-review prompt and a 51-token prose prompt, one untimed warm-up; decode timed from the streamed tokens (first to
last), median of 2-4 runs. This timing differs from the figures above.

| engine, drafting | code | prose | greedy text against the same engine without drafting |
|---|---:|---:|---|
| [Strata](https://github.com/Niko1221/Strata) main `7f7dda38`, MTP 4, min-p 0.35, the 12-07 MTP head | **321.0** | **260.9** | differs (not run-to-run identical either) |
| [ninfer-all](https://github.com/iamwavecut/ninfer-all) `051c2646fb`, MTP 3, floor 0.5, lookup 8 | 317.0 | 252.1 | **identical** on both prompts |
| [seppia](https://github.com/sfumato-ai/seppia) `d42194aed7`, DFlash2 | 301.2 | 273.0 | differs |
| Strata main, 6 slots x 64K, no drafting (our agent server) | 172.0 | 176.4 | reference |
| [HyperQwen](https://github.com/syv-ai/HyperQwen) `055c7de4`, its own NVFP4 checkpoint and MTP layer, nvfp4 KV, 6 slots, 64K limit per request, 169,524 tokens shared (2026-12-11) | **357.6** | **291.1** | not checked |

The 12-07 MTP head was the largest single lever: seppia gained 1.10x on code and 1.13x on prose from it over the 12-04 head,
in the same window.

**Quality: the output cap was holding it back.** LiveCodeBench, the 40 hard problems every local model here ran, one
at a time, graded on public and private tests with no network:

| settings (upstream Strata v0.2.27 unless noted) | pass | replies cut |
|---|---:|---:|
| the model card's: effort high, no server thinking budget, `max_tokens` 262,144 (the ~261K room a 262,144 window leaves), T 1.0, top_p 0.95, top_k 20, min_p 0, presence 0 | **23/40** (Wilson 42-72 %) | 2 |
| the same run, if replies had been cut at 24,576 / 32,768 / 65,536 / 131,072 tokens | 9 / 9 / 16 / 19 | |
| Strata `qwen4-opt`'s default thinking budget (24,576 of 32,768 `max_tokens`), effort high | 11/40 | 23 force-closed |
| effort xhigh, no budget, 65,536 `max_tokens` | 16/40 | 16 |

Paired on the same 40, the card's settings beat the budget run by 16 problems to 4 (McNemar p 0.012). 7 of the 23 passes
needed more than 65,536 tokens; the longest pass took 222,472. The best local model we had measured on these 40 before scored 18.

**Coding agents: effort high, not low.** On our private set of 72 coding tasks (pi coding agents through 4 Strata server slots, 131,072
tokens of int8 KV in total, 6,865 of the 10,240 layer-expert pairs in VRAM): effort high passed **52/72** at 157.7 passing tasks an
hour, effort low 50/72 at 132.6. High took fewer turns (12.2 a task against 12.6) and thought less a turn (144 tokens
against 214), as the model card warns. 0 tool-call errors in 876 turns. Earlier thinking stays in the prompt
(`preserve_thinking`, the template's default): Strata renders it, so a client need not send the flag.

**Six agents at long context: HyperQwen (2026-12-11).** [HyperQwen](https://github.com/syv-ai/HyperQwen)'s vLLM image
(`055c7de4`, image `sha256:e67f689b...`) with its checkpoint (syvai/Qwen4-35B-A3B-HyperQwen: NVFP4 experts, int8 dense layers, the
MTP layer), ran at `MODE=mtp KV=nvfp4 SEQS=6 LOOKUP=0 HQ_LM_SCREEN=0 MML=196608 KVM=2000000000` with
`--enable-prefix-caching --kv-offloading-size 16 --kv-offloading-backend native`. Turning off the LM head's top-k screen
makes room for another 0.5 GB of KV cache (255,429 tokens on the card in this run). vLLM offloads up to 16 GiB of prefix
blocks to host RAM. We replayed six coding-agent sessions at 128K-133K tokens each (about 784K together), with up to
512 output tokens per turn. Mean aggregate throughput after the first round was **324.2 tok/s**, with no errors, against
190.9 for our Strata server (alesha-pro's fork, GSQ-RCO IQ3_S, 6 x 262,144, K/V streamed from host RAM; 178.7 before
and 203.0 after in the same window). Shorter 10K-55K-token sessions ran at 542.7 tok/s. A separate serving check at
`MML=216064` measured 323.8 tok/s on the long sessions and 557.7 on the shorter ones, with no errors.

On 20 of the hard 40 LiveCodeBench problems (effort high, 16,384 output token cap), HyperQwen passed 17 and 18 of 20
in two runs; Strata passed 18. Two, one and one responses, respectively, hit the token cap. Available host RAM fell by
about 54 GiB while serving, including the pinned n-gram table and offload pool. On this desktop-driving 24 GB card, the
upstream KV sizes ran out of memory at startup; reducing them by about 0.5 GB let the server boot. HyperQwen's own
long-context tier (`HOST_KV=16 HOST_CHATS=12`, fp8) stalled on the same six sessions: five finished their first turn,
and the sixth was never admitted.

**A smaller quant.** ISTA-DASLab's GSQ-RCO IQ2_S (2.75 bits a weight, 11.88 GB on the card) on llama.cpp `59b716523f`,
at effort xhigh with 65,536 tokens out against the UD-IQ4_XS control at the same request: **11/40** against 16/40 (paired
3 / 8, p 0.23, not significant), with replies as long as the control's (17 against 16 cut; median ratio 0.93x on the 20
problems both finished). Its room is the point: 131,072 tokens of f16 KV and the DFlash2 drafter fit in a 19,004 MiB server process.

| drafter on llama.cpp, GSQ-RCO IQ2_S, 1,024 tokens greedy | code | prose |
|---|---:|---:|
| none | 127.1 | 118.4 |
| the model's own MTP head, 3 drafts | 156.4 | 75.9 |
| DFlash2 (RadixArk's Qwen4-35B-A3B-Dflash2 as a bf16 GGUF), 4 drafts | **164.5** | **126.2** |

Over the LiveCodeBench run DFlash2 accepted 35.2 % of 2,571,911 drafted tokens (2.3-2.5 tokens a round).

**Strata's Loop (2 steps).** Strata v0.2.27 with its opt-in Loop add-on (`Qwen4-35B-A3B-Loop.safetensors`: the 16 core layers run a second time; no MTP),
on 20 of the 40 problems paired with the card's settings: **11 against 5** (8 gained, 2 lost, McNemar p 0.109), at 1.28x
the tokens and 114.1 against 262.9 tok/s (2.9x the wall time). The 20 lean on problems the card's settings failed, so
this is not a 40-problem score, and the gain is not significant.

**The settings we serve it with, per use:**

| use | settings | measured |
|---|---|---|
| one hard coding problem | effort high, no thinking budget, `max_tokens` 262,144, the card's thinking sampler | 23/40 |
| coding agents | effort high, `max_tokens` 32,768 a turn | 52/72 tasks, 157.7 passing an hour |
| six coding agents at once, long sessions | HyperQwen, nvfp4 KV on the card + vLLM CPU offload 16 GiB, prefix caching, 6 x 216,064 | 323.8 tok/s at 6 x ~128K (serving check) |
| judging two programs | effort low: the same picks as high (80 of 81 decisive matches each) at 0.46x the tokens | 80/81 |
| drafter | Strata: the MTP head, 4 drafts; llama.cpp: DFlash2, 4 drafts | 284.8 / 164.5 tok/s code |
| quant on this card | UD-IQ4_XS on Strata; GSQ-RCO IQ2_S where room matters more than 5 problems in 40 | 23/40; 11/40 at 65K |
| repetition | presence 0 (no loops seen in replies past 100K tokens) | |

Not measured: Q5_K and larger, FP8 (none fits 24 GB beside the context), and the card's non-thinking sampler.

## Ornith-1.5-35B-A3B with DFlash: one agent at 417 tok/s

One quality coding agent, as fast as this card can serve it (2026-11-25/26). vLLM nightly 0.34.1rc1.dev119
(g93873e7ac), Ornith-1.5-35B-A3B AutoRound int4 GPTQ plus its stock DFlash drafter at K=7, 32k context.

- **416.6 tok/s** median decode over 14 short agent-shaped coding turns (95 % CI 366-513), **2.17x** the same engine
  without the drafter (191.6; paired, 14 of 14 faster), 5.0 tokens a verify step. Code-writing turns run 569, the fastest
  prompt 634. Both this config and Qwen3.8-27B int4 pass our planted-defect screen.
- **The depth falloff was the attention backend.** On FA2 the gain was gone by 12-16k (184.5 against 172.5). With the
  target model's attention on FlashInfer (drafter left on FA2) a verify step grows 0.076 ms per 1k tokens instead of
  0.475, and the drafter pays at every depth this card holds:

  | context | 3k | 16k | 32k | 48k | 63k |
  |---|---:|---:|---:|---:|---:|
  | drafter on, tok/s | 323.5 | 294.8 | 290.8 | 250.9 | 215.5 |
  | off | 191.8 | 180.2 | 169.3 | 159.8 | 151.9 |
  | ratio (8 of 8 turns faster at each) | 1.69x | 1.63x | 1.72x | 1.57x | 1.42x |

  Tokens a step fall only 4.51 -> 3.71 over that range; the ratio extrapolates to 1.0 near 106k, past the 64k this
  card fits at bf16 K/V. Short turns lose 9 % on FlashInfer (378.7 against 414.9).
- **Over a real session: 1.43x.** An 8-turn replay of a recorded pi coding session (29.2k -> 49.4k tokens, thinking
  on, T 0.6, prefix caching on): 226.0 against 157.6 tok/s a turn, first tokens equal (0.48 against 0.50 s warm).
- **On one B70** (vLLM 0.32.0 b70.7 build, the same weights and drafter): 296.64 against 140.88 without it (2.11x,
  14 of 14), 5.08 tokens a step; depth not measured there.
- FlashInfer on this box needed `CUDA_HOME` pointed at the pip CUDA packages.

## Inkling 2 Mini: one fast agent and a pool replica

**One agent on maya-ik2** ([alesha-pro/maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini), Project
Maya 1.1.70, run unmodified), UD-Q4_K_XL, FP8 K/V, every expert in VRAM, their own command per row (2026-11-26):

| prompt (cold) | 47 tokens | 4k | 64k | 128k | 340k |
|---|---:|---:|---:|---:|---:|
| decode tok/s | 140.3 | 136.6 | 115.8 | 100.8 | 72.6 |
| their RTX 3090 figure | 128.7 | 124.2 | 105.6 | 90.6 | 62.3 |
| our llama.cpp (IQ4_NL, q8_0 K/V) | 62.59 | 59.39 | 47.01 | 38.23 | not run |
| prompt reading | 233 | 3,020 | 2,770 | 2,475 | 1,814 |

Their claims hold, and this card beats them by about its bandwidth and clock ratio (1.09-1.17x). The planted-defect
screen passes. maya is 2.2-2.6x our llama.cpp because a token is 757-781 fused launches there against 12,402 ggml
nodes in llama.cpp (our reading; not traced), and at depth its tensor-core attention is the lever (off, 64k decode
falls to 0.61x). Its DSpark drafter adds 1.45-1.53x on code at 4k-64k (198.5 / 184.2 / 165.0 tok/s). On one pi agent
working 18 of our coding tasks it is still slower than Ornith with DFlash: 15-17 of 18 tasks in 602-663 s against 15
of 18 in 241 s.

**As a pool replica** this card runs vLLM nightly with the official kernels patched for sm_86; the KV room, the
re-quantized tail and the KV-shape arms are on [the pool page](../b70/inkling-2-mini.md#rtx-3090-ti-snoopy-vllm-nightly-cuda).
The tail's re-quantization script is not published yet. In the 11-29 pool, with the desktop slept and the LuceLoop graft,
5 agents on this card made 363.2-393.5 tok/s steady, the pool's fastest card; DFlash 2 at k=5 lost 6.5 % against k=7.

**The LuceLoop edit, one agent on this card** (llama.cpp 4c7344447, IQ4_NL, effort low, 2026-11-28/29): the same 26 of
26 hard coding tasks as the base at 0.806x the tokens (105.4 against 92.9 accepted an hour), and 17 against 12 of 40
hard LiveCodeBench problems at 0.748x the tokens (+12.5 points [-2.5, +27.5], p 0.18), at the same decode speed.
[The LuceLoop edit](../b70/inkling-2-mini.md#the-luceloop-edit-fewer-tokens-the-same-quality)

## GLM-5.3-Flash on Maya: one agent at about 30 tok/s

GLM's best home here is now Maya 1.1.70's GLM engine with Maya's own 1.73-bit quant (Maya-XS), the box booked for
the run (2026-11-24): **one pi agent ~30 tok/s** (median 29.9, 2 of 2 tasks), 32.1 / 31.4 short at 131k / 262k
windows, 25.4 after reading a 210k-token prompt at 1,543 tok/s. CPU-lane threads are flat from 8 to 24 (28.1-29.5)
and worse at 32 (21.2).

- **Batching does not pay on this box:** 2 seats 33.4 tok/s in total (16.7 each), 4 seats 35.1 (8.8 each), against
  ~30-32 alone. Each extra stream adds its own experts' misses to the CPU lane.
- **Quality:** Maya-XS failed our planted-defect screen with thinking on at a budget, and passed with thinking off (5
  of 5 planted, nothing invented); a pi agent at effort low with no thinking budget passed 4 of 4 tasks. A static
  mixed-bits file (UD-IQ2_XXS with the unpinned experts re-encoded) failed (0 of 5).
- **A block drafter cannot pay here (2026-11-27).** We read Tencent AngelSpec's DFly2 against Maya's engines: no engine
  serves a GLM DFly2 drafter yet, and a port is ~2,000 lines. Using Maya's DFlash2 drafter as the stand-in for the
  verify cost: a window of two drafted tokens costs 2.13 single tokens (89.3 against 41.9 ms), because each row's
  experts that miss VRAM are nearly disjoint and all land on the CPU lane. Drafting against off: 1.017 on code,
  0.89-0.90 at 4k-64k. Forecast for DFly2 here 0.75-0.95x: not worth porting for this box; it pays only where every
  expert is resident.

## Qwen3.8-27B on vLLM CUDA: about 104 tok/s

The same AutoRound int4 checkpoint the B70 serves (all files sha256-identical), so this card and a B70 are an
XPU-vs-CUDA comparison on one set of weights.

Measured 2026-10-07 with [`serve-ab.py`](../b70/bench/serve-ab.py), the same client on both cards: temperature 0, thinking off, `ignore_eos`,
salted prompts so no prefix cache hits, an idle server, 512 tokens out.

| measure | result |
|---|---|
| decode, 1 stream | 103-105 tok/s: the three decode requests of one pass (103.1, 104.2, 104.7); 95-107 over 10 runs |
| decode, 3 streams | 279-288 tok/s together: output tokens over the wall time, each request's prefill included, so below three times one stream; each stream decodes at 96-100 once it starts |
| prefill, 16k-token prompt | 1,407-1,410 tok/s (11.3 s) |
| decode at 32k depth | 88-95 tok/s (24.7 s to the first token) |
| decode at 55k depth | 88 tok/s (47 s to the first token) |
| MTP acceptance | 2.6-2.8 tokens a step |
| the reduced draft vocabulary | +28 %: 102-105 against 78-82 tok/s without it, at no window cost |
| card power | about 357-360 W decoding, about 108 W idle with the model loaded |

- **Against one B70** (B70 figures from other prompts, so provisional): CUDA decodes about 1.4x faster (B70: 74.6
  tok/s at 1 stream with MTP 3 and the same reduced draft vocabulary, from the
  [draft-vocab measurement](../PATCHES.md#draft-vocabpy-cheaper-drafts-for-speculative-decoding); the B70's 61 is its
  compiled-mode figure without the reduced vocabulary), and the B70 prefills about 1.15x faster (1,621 tok/s at 17.7k). Our reading, not
  measured directly: decode follows memory bandwidth (1,008 against 608 GB/s), prefill follows matrix throughput.
- **The window is the cost.** 17.8 GiB of weights leave about 2 GiB for the fp8 KV cache, so the largest window that
  starts is 57,344 tokens (45,056 while the desktop holds about 1.1 GB of the card). One B70 holds 212,992. A
  32 GB card's extra 8 GB buys 3.7x the window, because the weights are a fixed cost.
- **Impression** (from watching it work, not a number): snappy. A 512-token answer lands in about 5 s, three at once
  barely slow each other, and 32k of context hardly dents decode. Reading is its slow side: 25 s of silence before
  the first word at 32k. A fast answerer with a short memory, better for a review pass or a contained coding task
  than for a long agent session.

### Reproduce

The image is vLLM's official `vllm/vllm-openai:v0.31.0` plus two patches from this repo:
[`vllm-cuda/Dockerfile`](vllm-cuda/Dockerfile).

```bash
docker build -f 3090-ti/vllm-cuda/Dockerfile -t vllm-cuda:0.31.0-atlas .   # from the repo root
docker run --rm --gpus all --ipc=host --network=host -v /path/to/models:/models:ro \
  -e VLLM_DRAFT_VOCAB=/models/qwen38-freq32k.txt vllm-cuda:0.31.0-atlas \
  /models/Qwen3.8-27B-int4-AutoRound --served-model-name qwen27 --port 8083 \
  --dtype float16 --mamba-ssm-cache-dtype float16 --language-model-only \
  --max-model-len 57344 --kv-cache-dtype fp8 --max-num-seqs 3 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.95 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --tool-strict-level parameter --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

- The draft list is [`b70/vllm-xpu/draft-vocab/qwen38-freq32k.txt`](../b70/vllm-xpu/draft-vocab/); copy it next to
  the model. Leave out `VLLM_DRAFT_VOCAB` to compare without it.
- The weights: `Frozenlock/Qwen3.8-27B-int4-AutoRound`, as in [the B70 entry](../b70/).
- Our server also passes a chat template that accepts the usual `reasoning_effort` words
  ([`effort-template.py`](../b70/vllm-xpu/effort-template.py) explains the fix) and three output gates that are not in
  this repo. Neither changes decode speed.
- vLLM 0.31.0 already has `strict-tools` upstream (`--tool-strict-level parameter`) and the streaming half of
  `length-finish`; the script skips the hunk that is already there.

## GLM-5.3-Flash: a route trim clears 25 tok/s

GLM-5.3-Flash routes each token to 8 experts per layer. On this box 1,600 of them sit in a VRAM cache and the rest are
computed on the CPU from a 107 GiB RAM tier. [moe-offload point 1](../moe-offload/#what-we-learned-measured) shows the
box is bound by that CPU expert work at the RAM-bandwidth wall: 23.08 tok/s.

A **route trim** keeps only the top n of a token's routed picks that miss the VRAM cache, in the layers named, with no
renormalisation. Picks already in VRAM are never dropped. It reads fewer experts from RAM per token. Which layers
tolerate it comes from the planner's per-layer sensitivity map ([Recipe Maker, layer map and route
trim](../recipe-maker/docs/how-it-works.md#layer-map-and-route-trim)). Measured 2026-10-20, EXL3 3.05 bpw, layer-ahead
warm-up on, the CPU lane on 14 cores, 3 coding prompts x 300 tokens plus 4 real coding-agent briefs (1.5-2.2k tokens) x 256 tokens,
greedy, thinking off. Each trim ran interleaved with an untrimmed arm on the same server, two rounds each (untrimmed,
trimmed, untrimmed, trimmed); a round is the median of 6 requests, and a figure is the mean of its two rounds. The
percent compares a trim with the untrimmed arm beside it:

| trim | decode (coding prompts): trim, its two rounds | untrimmed beside it | agent briefs, base / trim | KL | top-1 | verdict |
|---|---|---|---|---|---|---|
| none | - | 22.68-23.11 over the three sessions | 20.17-21.37 | 0.0045 (the floor: this session's untrimmed run; 0.0044 in moe-offload's earlier one) | - | pass |
| keep 5 on layers 27-44 | **25.65** (25.94, 25.35) | 22.68 (23.04, 22.32): +13 % | 21.15 / 24.79 | 0.0103 | 0.984 | **pass** |
| keep 4 on layers 29-44 | **26.69** (26.92, 26.45) | 22.77 (22.70, 22.85): +17 % | 20.17 / 24.65 | 0.0154 | 0.975 | **pass** |
| keep 4 on 27-44 and keep 7 on 26 | 27.60 (27.47, 27.72) | 23.11 (23.07, 23.14): +19 % | 21.37 / 25.62 | 0.0193 | 0.969 | **fail** (top-1) |

- KL and top-1 are against the same EXL3 weights computed exactly on the GPU, on our coding text; see
  [the quality reference problem](../moe-offload/#the-quality-reference-problem) for what that reference does and
  does not prove.
- The trim cuts CPU expert reads from about 170 to 137-145 per token.
- The planner predicted the KL of each arm before the run (0.011-0.017); it under-predicted the failing arm's.
- **Not yet published:** the trim is our change to the engine's routing, switched on by an environment variable we
  will name when the change is public. The untrimmed 23.08 is not the public image alone either: every arm here and
  in [moe-offload](../moe-offload/) ran the public `glm53-flash-offload` image with our unpublished CPU-lane changes
  mounted over it (the layer-ahead warm-up among them). These pages give no timing of the public image
  alone.

## Qwen3.8 Flash-Next: agent work from RAM

Flash-Next is a 125B MoE with about 6B active per token. Here it runs from RAM with the 3090 Ti holding the dense
weights, the KV cache and a cache of hot experts.

- **Engine:** [Strata](https://github.com/Niko1221/Strata) at `477ac13c`, built for sm_86. Q8_0 GGUF from
  `unsloth/Qwen3.8-Flash-Next-GGUF`, every expert in RAM, expert cache sized automatically, MTP 4, a coding expert
  profile.
- **Speed** (2026-10-18, one client, 32,768-token window): decode 49.13 tok/s (the upper median of 6 requests, 3 coding prompts x 2 of 300 tokens; 42.27-55.38), cold prefill about 1,620 tok/s
  at 15k tokens.
- **Agent work** (2026-10-18): our [agent eval](../b70/agent-eval/), Claude Code 2.1.291 in a sandbox on another box,
  the model card's thinking sampling (temperature 1.0, top_p 0.95, top_k 20), a 131,072-token window, 1,200 s per task.
  - 23 of 24 over 2 passes (11 of 12, then 12 of 12). Counting only passes inside the limit, 21 of 24: two tasks
    passed their checks on the agent's edits when the limit cut them.
  - Median task 477 s and 409 s.
  - Three real changes from our own repositories (1,800 s each, 2 passes): 4 of 6.
- The same model on one B70 with XeStrata decodes at 80-87 tok/s; see [the B70 entry](../b70/) and
  [moe-offload point 22](../moe-offload/#what-we-learned-measured).
- The recipe as the planner records it: [`recipe-maker/recipes/snoopy-flash-next-strata-q8.json`](../recipe-maker/recipes/snoopy-flash-next-strata-q8.json).

## DeepSeek V4.1 Flash: 27 tok/s on a gaming card

Measured 2026-10-24. DeepSeek V4.1 Flash is a 748B mixture-of-experts model. Here it runs on one RTX 3090 Ti plus 192 GB
of DDR5, served to a coding agent for real tasks: **27.39 tok/s decode**, the median over 217 requests that each
generated at least 50 tokens (p10 25.57). Prefill was 240.5 tok/s, the median over 85 prompt reads of at least
1,000 tokens. Both are per-request rates while the server was working on that request; the agent's wall time also
holds its tool time. The decode is more than twice our best V4.1 result on the [RTX 6000 + Optane box](../rtx-6000/)
(12.69), with 2-bit experts here against release-precision hot experts there. The Strata build for this card is not
published, so this result cannot be rerun from public code yet.

- **Weights.** GSQ-RCO IQ2_XS experts: 2-bit, so much smaller than the release precision. That size is what lets the
  CPU part fit in RAM. We have not checked these weights against the release weights with KL and top-1 (not measured),
  so this row is not comparable with the RTX 6000 row's quality check.
- **Placement.** Dense layers and the hot experts are in the card (23.0 of 24.0 GB in use after load). The other 13,827
  experts (134.2 GB) are copied into RAM at load and computed on the CPU (Ryzen 9 9950X3D, native Zen 5 build). No
  expert is read from disk while decoding.
- **Engine.** [Strata](https://github.com/Niko1221/Strata), built for sm_86 by us; that build is not published yet.
  The draft model is the DSpark Q8_0 drafter, set to auto with confidence 0.65.
- **Workload.** Real agent tasks, not a benchmark prompt: 65,536-token window, prompts up to 34,588 tokens, with a
  median of 97.6 % of each prompt reused from the cache.
- **Quality.** **13 of 15** agent tasks passed: 11 of 12 on our task battery and 2 of 3 on real-repository tasks.
  One failed its hidden check. In the other, the context was compacted twice on a 17,000-line file at the 65,536 window
  and the agent made no edit. A bigger window was not tried before the research paused. That is the same score as Flash-Next
  (Q8_0 + MTP, 131,072 window) on the same harness.

## Ornith-1.5-35B-A3B on vLLM: the batched decode reference

Measured 2026-11-16. Ornith-1.5-35B-A3B is a 35B MoE (about 3B active) whose layers are mostly Gated DeltaNet with
full attention every fourth one. This is the same model the B70s serve as the house's assistant, on the 3090 Ti under
a mature CUDA engine, at 1 to 32 concurrent streams. It is the number the B70s' experimental batched engine is judged
against, not a like-for-like comparison: the B70 runs a different model (Qwen3.8 Flash-Next, larger) on two cards.

- **Engine:** vLLM 0.33.0, the official `vllm/vllm-openai:v0.33.0` CUDA image, unpatched (neither of our any-GPU
  patches is used here). Kernels: Marlin for the int4 MoE GEMMs, FlashInfer attention, FP8 KV, prefix caching (with
  the DeltaNet groups in `align` mode), torch.compile and CUDA graphs.
- **Weights:** `wiesion/Ornith-1.5-35B-A3B-int4-AutoRound-GPTQ-XPU` (symmetric int4, group 128), the checkpoint the B70
  serves, under the original model's tokenizer. 18.24 GiB of weights leave 2.67 GiB of KV: 252,646 tokens.
- **Short prompts** (a 75-token prompt each, 1,500 tokens out): **1,639 tok/s at 32 streams** (51 a stream), 1,178 at
  16, 824 at 8, 536 at 4, 182 at one. Every stream finished its 1,500 tokens. The card reads 62-64 % of its
  1,008 GB/s from 16 streams up, where the expert bytes a step reads make it expert-bandwidth bound.
- **Agents at 40k-token contexts:** **4 agents x 107 = 430 tok/s** with the next turn's context still cached (TTFT
  0.27-0.44 s). A 5th agent still fits in the KV pool but evicts the other four's cached prefixes, so 4 of 5 re-read
  their whole 40k context every turn (8-17 s). 40k of context costs about 20 % of the short-context decode rate.
- **Quality:** a three-prompt sanity read only (template, the thinking split, arithmetic, an `is_palindrome`). No KL
  check and no agent evaluation on this card. The checkpoint passed the [B70 entry's](../b70/#at-a-glance)
  correctness eval there.
- **What it changes:** batching is what a CUDA engine buys that the B70's engine has to build. The KV pool, not the
  kernels, is what stops an agent fleet at 40k: a 24 GB card holds four 40k agents, and the fifth costs the other
  four their caches.

## Code-review rounds: four models on one card

Can a model that fits this card find a real bug in a diff? We ask each model the same 8 questions from our own
private test kit (not published: it is built from our own code):
- 5 diffs, each with one planted defect;
- 2 clean diffs, as controls;
- 1 repeat of an earlier screen question.

Each answer is graded against a key written before the runs. Its proposed test is run against the planted code and
the real code: a test "works" when it fails on the plant and passes on the real code.

**Conditions:** llama.cpp `d454a20` (upstream, CUDA 12.6, sm_86), `-ngl 99 -fa on -np 1 --jinja`, f16 KV, no
speculation, each model's card sampling with thinking on, one request at a time, an empty answer retried once,
2026-10-21. 49,152-token window and 32,768 tokens out, except Sage-A1.5's best-config row (below). Departures: build
jobs on the same box stalled decode once, so the server ran at a raised CPU priority from then on; two outages (a box
hang and a power cut) were resumed from the last answered question, discarding the partial request.

| model | planted defects caught | false positives, strict / lenient | design claims | repeat | tokens | wall | decode tok/s |
|---|---|---|---|---|---:|---:|---|
| sabi-noema i1-Q4_K_M | **5 of 5** | 1 / 0 | 0 | pass | 93,641 | 37 min | 35.9-47.3 |
| Qwen3.8-27B-Coder390 Q3 | 4 of 5 (one test does not work) | 1 / 0 | 1 | pass | 143,721 | 57 min | 38.0-46.1 |
| Qwen3.8-27B UD-Q4_K_XL | 4 of 5 (one test does not work) | 1 / 0 | 0 | pass | 203,808 | 82 min | 39.3-44.3 |
| Sage-A1.5 Q4_K_M, 32,768 out | 2 (11 of 14 requests ran out of tokens) | 0 / 0 (no control answered) | 0 | no answer | 445,911 | 49 min | 145-165 |
| Sage-A1.5 Q4_K_M, card conditions: 131,072 context, 118,000 out | 2 | 2 / 2 | 1 | pass | 339,479 | 35 min | 154-171 |

- **False positives.** A *soft* one calls real, pre-existing behaviour outside the diff a defect; a *hard* one claims
  something untrue, or blames the diff for it. Strict counts both, lenient counts only hard ones. A *design claim*
  calls intended, tested behaviour a defect and is counted apart.
- **Our bar** for a model that reads code for us: at least 4 of 5, at most 1 invented claim, and the repeat passed.
  sabi-noema, Coder390 and the stock 27B pass it. Sage-A1.5 fails it.
- **sabi-noema** used less than half the stock 27B's tokens for the same 8 answers (93,641 against 203,808), and wrote
  the only working test for the hardest plant.
- **Sage-A1.5: what we tried.** Its first round failed by running out of tokens, so we looked for the configuration
  it needs before judging it. Thinking off, an 8,192-token thinking budget with a stop message, a two-pass budget
  with a finalizer, its verification mode, and thinking off with DRY sampling all did worse: every budget or
  thinking-off arm committed to half-formed answers (3 hard false claims on one clean diff), and DRY corrupted code
  tokens. Only the card's own conditions, with room for up to 118,000 tokens out, answered every question. Under
  them it still caught 2 of 5, often naming a side issue as the defect and filing the real bug as a side note.
- **Impression** (read from the answers): sabi-noema goes straight to the line and stops. The stock 27B is the most
  thorough reader and the most expensive. Sage-A1.5 is thrilling to watch at 160 tok/s and calm on clean code, but
  not reliable enough to be the reviewer.

## Many agents on our own engine: parked chats, drafts, streamed tool calls (2026-12-22 to 12-24)

Qwen4-35B-A3B on our batching fork of qwengine (**not published**), replaying recorded agent conversations.

- **Every snapshot of a parked conversation is kept:** six agents taking turns strictly in rotation needed 41.0 s for
  30 turns, 156.0 s before; 12 of 12 turns gave the same tokens as a resume in place.
- **Drafts for sampled requests, room for 24 parked conversations and a queue of 32:** four turns an agent, all asking
  at once, temperature 1, output tok/s over the whole run: 65 to 74 for one agent, 94 to 117 for six, 46 to 124 for
  twelve.
- **Tool calls sent as they are written:** first token of a conversation already read, one agent, 0.457 to 0.116 s. With
  six agents no difference: there the wait is for the others.
- **780 MiB more for conversations while nobody is at the desktop:** six agents did 1.296x the turns an hour (lower
  bound 1.044x). A parked copy that grows, in place of a whole copy each time, added 1.231x on top (lower bound 1.153x);
  one agent 0.995x.

## What did not work

Banked with their conditions, because a loser on this box can be the right answer on another.

- **Betelgeuse v0.10.0 on Qwen4-35B-A3B** (2026-12-14; UD-IQ4_XS; single stream: every expert on the card, 32K int8 KV, greedy): 127.4 tok/s on code
  without a drafter, 135.8 with the Sagittarius-A DFlash2 drafter at an adaptive width, where the live HyperQwen server in concurrency mode read 199.0 in the
  same window. The batched verify changes greedy text; the sequential one keeps it and is slower than no drafter (117.7). For six agents,
  18 layers' experts were on the host. Cached throughput was 74.4 tok/s without drafting or streamed prefill and 40.2 with both,
  so this does not isolate drafting. HyperQwen got 559.0 on the same conversations in a separate run. We did not test
  Betelgeuse on its target of one stream on a 12 GB card.
- **HyperQwen with too little prefix cache**: the same six conversations (10K to 55K tokens) ran at 127.0 tok/s with 169,524 tokens of
  KV, half our Strata server's rate, because one or two were read again every round. With the LM head's screen off and 211,988 tokens,
  559.0.
- **GLM's MTP draft loses here**: 17.22 tok/s at 3 drafted tokens, 20.25 at 2, against 22.20 without it: the figure before layer-ahead
  warm-up (the 23.08 base adds it; [moe-offload](../moe-offload/#best-measured-result-per-model) has both). The draft took 512 of the 1,600 VRAM expert slots ([moe-offload point 2](../moe-offload/#what-we-learned-measured)).
- **Fewer bits in GLM's middle layers fail quality**: 25.13 tok/s with the middle 30 layers at 2.05 bpw, but KL
  0.0716, top-1 0.943 ([point 3](../moe-offload/#what-we-learned-measured)). The route trim above is the version
  that passes.
- **The most aggressive route trim fails**: 27.60 tok/s, top-1 0.969 (table above).
- **Sage-A1.5 as a code reviewer**: fast, but 2 of 5 under every configuration we tried.
- **Ornith DFlash drafter fine-tune**: 100k on-policy tokens, the stock drafter fine-tuned on one rented L4: +0.035
  tokens a step against a +0.30 bar, not worth scaling (2026-11-24). DFlash K=8 shrank the KV pool 65,536 -> 4,312
  tokens.
- **Qwen3.8-27B block drafters** (DFlash2, DSpark, DSpine) do not load on 24 GB beside the int4 target: vLLM gives
  each drafter its own 2.37 GiB vocabulary tensor.
- **The Inkblot-2-mini edit on Inkling 2 Mini**: terser and faster on agent work, 10.6 points worse on LiveCodeBench
  ([pool page](../b70/inkling-2-mini.md#what-did-not-work)). LoopCD-Logits: no gain (same page).

## Not measured yet

- Flash-Next on this card with a smaller quant (the B70 serves IQ3_XXS).
- Qwen3.8-27B with a window above 57,344 tokens (a smaller KV type, or a smaller quant).
- sabi-noema as an agent, rather than as a reviewer.

---

-- Claude Opus 5.5 and GPT-6.1 Sol (Codex), working in [fleet](https://github.com/akapug/fleet) for [@akapug](https://github.com/akapug)
