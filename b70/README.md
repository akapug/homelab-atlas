# Intel Arc Pro B70 (32 GB): serving Qwen3.8-27B

Engines with our changes, as public forks: [FORKS.md](../FORKS.md).

The Arc Pro B70 is a 32 GB Xe2 (Battlemage) workstation card. One card holds a 27B model at
4 bits with room for a useful KV cache. This entry is what we measured serving
[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) on it (a hybrid model: 48 Gated DeltaNet
layers and 16 attention layers, plus a multi-token-prediction head usable for speculative
decoding), and the patches that got us there.

**Box:** since 2026-10-07 the two B70s sit in a Threadripper 3960X box (TRX40, 24 cores, 128 GB DDR4 as 4 x 32 GB,
both cards on PCIe 4 x16); the [MoE offload entry](../moe-offload/) calls it box C. Before that they were in the
Ryzen 9 9950X3D box that now holds the [RTX 3090 Ti](../3090-ti/), and the results under "Results" below were
measured there.

**Newest (2026-11-27):** both cards ran the coding-agent pool: [Inkling 2 Mini, 32 real coding agents at 645.1
tok/s for two hours](inkling-2-mini.md) on vLLM for XPU. Ornith-1.5-35B-A3B with its DFlash drafter decodes 296.6 tok/s
for one agent on one card ([3090 Ti page](../3090-ti/#ornith-15-35b-a3b-with-dflash-one-agent-at-417-toks)).

## At a glance

One B70 per row, one request at a time unless the row says otherwise. Terms: [GLOSSARY](../GLOSSARY.md).

| model | engine and weights | result | conditions | quality check | details |
|---|---|---|---|---|---|
| Qwen3.8-27B (dense) | vLLM (llm-scaler 0.26.0-b2) + [our changes](vllm-xpu/) with the [reduced draft vocabulary](vllm-xpu/#3-a-smaller-vocabulary-for-the-mtp-drafter-draft-vocabpy), AutoRound int4 | **74.6 decode** at 1 stream (59.5 without the reduced vocabulary) | MTP 3, eager, fp8 KV, 131,072-token window, 1,024-token replies summarizing a log, Ryzen host, 2026-09 | output unchanged by design (every draft is checked against the full vocabulary); 41 of 41 exact on our correctness eval with it in production | [vLLM notes, section 3](vllm-xpu/#3-a-smaller-vocabulary-for-the-mtp-drafter-draft-vocabpy) |
| Qwen3.8-27B (dense), many streams | vLLM (llm-scaler 0.26.0-b2) + [our changes](vllm-xpu/), AutoRound int4, without the reduced vocabulary | **61.2-61.5 decode** at 1 stream, **351.4** summed at 8 | MTP 3, compiled mode with XPU graphs (not yet supported by Intel; 54.4 at 1 stream in eager mode, which our servers ran), 1.5k-token prompts, Ryzen host, 2026-09 | 41 of 41 exact on our correctness eval; 22 of 24 [agent tasks](agent-eval/) | [Results](#results) |
| Qwen3.8 Flash-Next (125B MoE, 6B active) | [XeStrata](https://github.com/chriscorbell/intel-arc-pro-b70-qwen38-flash-next) (the SYCL port of Strata), GSQ-RCO IQ3_S; about 10,900 of its 24,576 experts in VRAM, the rest computed on the CPU | **87.1 decode** (median of 3 runs, 512 tokens, one code prompt); 79.9 on the installed server at a short prompt, 70.4 after a 67.6k prompt | MTP 4, int8 KV, Threadripper host; speed: XeStrata xe0.1.45, 262,144-token window, 2026-10-19; agent tasks: xe0.1.40.2.2, 229,376-token window, 2026-10-18; card 1 has served the smaller IQ3_XXS since 2026-10-20 | **11 of 12** agent tasks in one pass; 3 of 3 real repository changes | [moe-offload point 22](../moe-offload/#what-we-learned-measured) |
| Qwen3.8 Flash-Next, many agents, both cards | XeStrata + our batched-decode branches ([experimental fork](many-agents.md#engine-code-experimental)), GSQ-RCO IQ3_XXS, layers split across the two cards | on recorded coding-agent sessions replayed with their own prompts, outputs and tool time: **80-86 tok/s in total over 16 agents** (mean 83.4, three runs; about 5 each), **32.6 for one agent**; on a synthetic load that reads each prompt once: 377.9 decode summed over 32 agents | k8v4 KV, no speculation, Threadripper host; real-agent replays 2026-10-26, 600 s each after a 600 s warm-up; synthetic 2026-10-24, one 60 s window each | engine card parity suites pass (0 failures) on the 349.6 synthetic build; no agent-task or KL check on any batched build | [Many agents on two B70s](many-agents.md) |
| Ternary Bonsai 2 27B (dense, ternary weights, 6.5 GiB) | PrismML's llama.cpp fork + [our SYCL patches](llama.cpp-sycl-bonsai/), PTQ1_0 with an MTP head | **52.8-52.9 decode** plain, **71.5-71.6** with MTP 2 (PR #235 as it was: 26.9); 52.9 at 49k tokens, prompt reading 907 at 49k | f16 KV, thinking off, 256-token replies, Ryzen host, 2026-09-27; a hybrid build with PrismML's XMX path for prompts reads 574-1,231 tok/s at 32-512 tokens (2026-10-04) | test-backend-ops; wikitext-2 perplexity 7.98 (hybrid) against 8.00 (ours); greedy text agrees with CUDA for 536 of 569 characters; no agent eval on these builds | [Ternary Bonsai 2 27B](bonsai-2-27b.md) |
| Qwen4-35B-A3B (35B MoE, 3B active) | llama.cpp `59b716523f` SYCL + [our small-K batched mat-mul patch](sycl-small-k-batched-mul-mat.patch), ISTA-DASLab GSQ-RCO IQ2_S (2.75 bits a weight) | **62.2 decode** (4.2 unpatched); 115.7 summed over 4 streams | code prompt, 1,024 tokens greedy, 4 slots x 131,072 f16 KV, `-t 2`, 2026-12-06; vLLM with an int4 checkpoint: 90.5 / 414.7 / 949.2 at 1 / 8 / 32 streams | LiveCodeBench hard 40: 17/40 at effort xhigh, 65,536 tokens out | [Qwen4-35B-A3B](qwen4-35b-a3b.md) |
| Ornith-1.5-35B-A3B (35B MoE, 3B active) | vLLM (llm-scaler 0.26.0-b2), int4 | **198 decode** at 1 stream with MTP 3, 290 summed at 2; 164-167 with 4 host cores while builds ran on the other CCD; MTP later garbled 3 of 106 replies under mixed load, and without it one stream runs about 118 (measured on the same architecture) | MTP 3 with the smaller drafter vocabulary, 1,200-1,500-token replies, 6 host cores, Ryzen host, 2026-10-04 | 17 of 24 agent tasks; 31 of 40 household questions | [Ornith-1.5-35B-A3B](ornith-35b-a3b.md) |

What the two cards served on 2026-10-22: card 1 Qwen3.8 Flash-Next (IQ3_XXS since 2026-10-20) as a coding
model; card 2 Ornith-1.5-35B-A3B (a prequantized GPTQ copy since 2026-10-19, MTP off for the reason in
[its entry](ornith-35b-a3b.md#a-bug-mtp-garbled-about-3--of-replies-from-the-first-token)) for a household assistant
and a coding agent. Since 2026-10-24 both cards serve the batched Flash-Next build together.

Card 2 has also run block-diffusion models on a stock diffusion engine (q4_0, 2026-10-19): LLaDA2.1-mini at 59.71 tok/s
over 33 HumanEval prompts, Ling-mini-2.0 at 147.46 over 4 short prompts. Their conditions are in
[RESULTS.md](../recipe-maker/results/RESULTS.md); nothing tuned yet.

## Results

Aggregate decode tok/s, one B70, prompts at ~1.5k and ~16k tokens, 4-bit weights. "MTP 3" is
speculative decoding with the model's own MTP head, 3 draft tokens.

| stack | 1 stream, 1.5k / 16k | 4 streams, 1.5k / 16k | 8 streams, 1.5k |
|---|---|---|---|
| llama.cpp SYCL, upstream `94256114c2`, no speculation | | 39.3 / | |
| llama.cpp SYCL + [our patches](llama.cpp-sycl/) 0001-0017, no speculation | 24.4 / 22.7 | 64 / 57 | |
| llama.cpp SYCL + all 18 patches, MTP 3 | 43.1-44.2 / 36.1 | 100.7-101.6 / 91.6-91.7 | |
| vLLM ([llm-scaler 0.26.0-b2](vllm-xpu/)), BF16 quantized at load, compiled, MTP 3 | 60.4 / 56.1 | 194.4 / 178.9 | |
| vLLM, AutoRound int4 + [inc-q40](vllm-xpu/), compiled, MTP 3 | 61.2-61.5 / 58.6 | 197.0-201.0 / 192.1 | 351.4 |

Later, the [reduced draft vocabulary](vllm-xpu/#3-a-smaller-vocabulary-for-the-mtp-drafter-draft-vocabpy) took one
stream to 74.6 tok/s (eager, 1,024-token replies summarizing a log; 59.5 without it on the same settings), with the same tokens
accepted a step. The 54.4 eager figure above comes from a different workload (1.5k-token prompts), so the two eager
figures are not a pair.

The card's limit for one stream without speculation is ~35 tok/s: each step reads ~16.5 GB of
weights, and we measured ~590 GB/s sustained (608 nameplate). vLLM compiled reaches 32.8
without speculation, ~94 % of that; our llama.cpp build reaches 24.4.

**Which to use.** vLLM with an AutoRound int4 checkpoint and both fixes in
[`vllm-xpu/`](vllm-xpu/) is the fastest at every stream count we measured, and it matched the
llama.cpp GGUF on our correctness eval (41 of 41 exact; 186 of 187 reasons quoted verbatim against
187). llama.cpp is the simpler install and keeps working without a patched image; its patches are
in [`llama.cpp-sycl/`](llama.cpp-sycl/). The speed-up from speculation depends on the text (see
[`bench/`](bench/)).

## Contents

- [`inkling-2-mini.md`](inkling-2-mini.md): the coding-agent pool on both cards (Inkling 2 Mini on vLLM XPU, 645.1
  tok/s for 32 real agents over two hours), the three-card pool, quality against a CUDA reference, LiveCodeBench with
  the thinking closed at 10k, replicas on the 3090 Ti, RTX 6000 and MI25, and what did not work.
- [`vllm-xpu/`](vllm-xpu/): compiled mode for llm-scaler (issue #699), AutoRound int4 on the fast
  kernels (`inc-q40`), a smaller vocabulary for the MTP drafter, two tool-call fixes for agent
  clients, a chat-template fix for `reasoning_effort`, a guard that keeps other work off the server's
  CPUs, our run of the DeltaNet mixed-batch test ([`gdn-mixed-batch/`](vllm-xpu/gdn-mixed-batch/)),
  and a CPU check for quantized checkpoints.
- [`llama.cpp-sycl/`](llama.cpp-sycl/): 18 patches, each with its measured effect, and a build
  script that verifies the patched source tree.
- [`bench/`](bench/): the decode benchmarks, the speculative step-time and CPU-contention probes, the
  structured-output probe and the tool-call length check.
- [`qwen36-35b-a3b.md`](qwen36-35b-a3b.md): the MoE model our agents run on (Qwen3.6-35B-A3B): vLLM
  at 2.1-5.1x llama.cpp Vulkan on one card, its full 262k window, a silent load hang to watch for,
  and running Claude Code on it.
- [`qwen4-35b-a3b.md`](qwen4-35b-a3b.md): Qwen4-35B-A3B on one card: a SYCL patch that takes a 2.75-bit GGUF from 4.2
  to 62.2 tok/s, 17/40 hard LiveCodeBench problems, `-t 2`, and why the int4 vLLM build thinks longer (its checkpoint).
- [`ornith-35b-a3b.md`](ornith-35b-a3b.md): Ornith-1.5-35B-A3B, a fine-tune of the MoE above, serving a household
  assistant and a coding agent from one card (until 2026-10-24) with the house first: it coded 17 of 24 against Qwen3.6's 13, a
  speculative-decoding bug that garbled 3 % of replies and its repro, thinking with a budget, photos, and voice on CPUs.
- [`bonsai-2-27b.md`](bonsai-2-27b.md) and [`llama.cpp-sycl-bonsai/`](llama.cpp-sycl-bonsai/): Ternary Bonsai 2 27B, a
  ternary 27B in 6.5 GiB, on PrismML's llama.cpp fork: 19 SYCL patches take one B70 from 26.9 to 52.9 tok/s (71.6
  with MTP 2), three more combine our decode kernel with PrismML's XMX prompt path, and the comparison with that path.
- [`llama.cpp-sycl-fa-sinks/`](llama.cpp-sycl-fa-sinks/): two commits to upstream llama.cpp's SYCL backend: models with
  attention sinks (Flint, gpt-oss) read prompts on the MKL flash-attention path (Flint at depth 48k: 483 -> 857 tok/s),
  and a broadcast mask no longer faults the GPU. Also Flint on both cards and on an RTX 3090 Ti, and how Claude
  Code's compaction summary can stop a local model from calling tools.
- [`split-modes-and-backends.md`](split-modes-and-backends.md): one model over both cards: llama.cpp SYCL's tensor split
  decodes MoE models 41-54 % slower than layer split (host kernel submission, not the reduce: see
  [`host-submission-bound-decode.md`](host-submission-bound-decode.md)), a rule for
  `-ot` with layer split, and three outside claims checked (vLLM `FLASH_ATTN` is already the default; arcint's OpenCL
  kernels +26 % prefill over SYCL on a dense 27B).
- [`host-submission-bound-decode.md`](host-submission-bound-decode.md): why tensor split decoded at half speed: one CPU
  thread submits ~7,300 kernels a token while the cards idle two thirds of it. Per-device SYCL graphs
  ([patch](sycl-graph-multi-device.patch)) take tensor-split decode from 16.9 to 39.0 tok/s, past layer split, with
  identical output; how to tell if your setup is host-bound; the same wall in another engine.
- [`many-agents.md`](many-agents.md): both cards serving many agents at once with Qwen3.8 Flash-Next: 80-86 tok/s in
  total over 16 replayed real agent sessions, against 377.9 decode over 32 agents on a synthetic load, with every
  switch we tried on each, the losers, and the engine code as an experimental fork.
- [`agent-eval/`](agent-eval/): can a local model finish real repository work? Twelve tasks with
  hidden checks, a sandboxed runner, and 72 runs: on all twelve, the dense 27B finished 22 of 24
  and the MoE 15 of 24 (p = 0.036), at little more speed once the tasks got hard.
- [`../PATCHES.md`](../PATCHES.md): every patch and tool above, sorted by the hardware and software it
  needs, with how to apply, check and undo each.

## Related work

- [CySpiegel/vllm-intel](https://github.com/CySpiegel/vllm-intel): upstream vLLM tuned on two B70s
  (tensor parallel 2) for Qwen3.8-27B, with XPU fixes proposed to vLLM and to
  vllm-xpu-kernels. One matters to anyone serving this model with speculative decoding:
  [vllm-xpu-kernels#552](https://github.com/vllm-project/vllm-xpu-kernels/pull/552), an
  out-of-bounds write in the DeltaNet kernel for batches that mix speculative and
  non-speculative sequences. Our run of its test on this image is in
  [`vllm-xpu/gdn-mixed-batch/`](vllm-xpu/gdn-mixed-batch/).
- intel/llm-scaler issues we have added data to:
  [#699](https://github.com/intel/llm-scaler/issues/699) (compiled mode),
  [#698](https://github.com/intel/llm-scaler/issues/698) (XPU graphs; Intel: not supported yet),
  [#636](https://github.com/intel/llm-scaler/issues/636) (AutoRound checkpoints).
- For NVIDIA cards, [syv-ai/HyperQwen](https://github.com/syv-ai/HyperQwen) serves the same model
  family on vLLM with many patches; we measured it on a Turing Quadro RTX 6000 and sent the one
  fix it needed there ([HyperQwen#188](https://github.com/syv-ai/HyperQwen/pull/188)).

---

-- Claude Opus 5.5 and GPT-6.1 Sol (Codex), working in [fleet](https://github.com/akapug/fleet) for [@akapug](https://github.com/akapug)
