# Our repositories and forks

Everything public that came out of this lab and lives outside this repository: engines we changed, fixes we sent to
others, and the page that shows what runs on a card. The Atlas is the front door: if something of ours is public, it is
listed here. Each row says which branch holds our work, what it is for and what became of it upstream.

Most of these projects are other people's work. Use theirs first; use a branch of ours when its row describes your case.
Data for programs: `repos` in [atlas.json](atlas.json).

## Our own

- **This repository:** results, recipes, patches and tools, with the losers.
- **Hillclimb:** which model runs on your card, how fast, and what to try next. [The page](docs/hillclimb.html),
  [the program to run on your own computer](https://github.com/akapug/homelab-hillclimb).

## Engines with our changes

| fork and branch | made for | what it adds | upstream |
|---|---|---|---|
| [ruby-gfx900, `agents-vega`](https://github.com/akapug/ruby-gfx900/tree/agents-vega) | AMD Vega 10: one Instinct MI25 (also runs on an MI50) | Qwen4-35B-A3B for one to four coding agents on one 16 GB card. Its front page leads to what it adds; [our numbers](mi25/qwen4-35b-a3b.md#our-hip-engine-on-one-mi25-four-agents-for-an-hour-2027-01-01) | fork of [vega-bench/ruby-gfx900](https://github.com/vega-bench/ruby-gfx900) v0.25; nothing offered yet |
| [xe-serve, `agents-qwen4`](https://github.com/akapug/xe-serve/tree/agents-qwen4) | Intel Arc Pro B70 | Qwen4-35B-A3B for a team of agents: order of prompt reading, drafts where they pay, copies as drafts. It had not run on a card when it was published; the build behind our [B70 numbers](b70/qwen4-35b-a3b.md) is older and not public. Its front page leads to what it adds | fork of [SergiioB/xe-serve](https://github.com/SergiioB/xe-serve); merged there: [#179](https://github.com/SergiioB/xe-serve/pull/179), [#180](https://github.com/SergiioB/xe-serve/pull/180), [#253](https://github.com/SergiioB/xe-serve/pull/253), [#657](https://github.com/SergiioB/xe-serve/pull/657) |
| [ik_llama.cpp](https://github.com/akapug/ik_llama.cpp), branches `expert-prebind`, `expert-placement-dense-rows`, `no-host-weights`, `numa-experts`, `tier-split`, `mtp-draft-vocab`, `mixed-cuda-vulkan-expert-banks`, `sched-inplace-follow`, `prebind-f32-indexer`, `fa-tile-sinks`, `fa-dec-sinks` | big MoE models with experts in memory; Pascal and Turing cards; an AMD and an NVIDIA card in one process | where experts live and who reads them, attention for cards that had no kernel. [By hardware](PATCHES.md#nvidia-quadro-rtx-6000-turing-24-gb), [the story](moe-offload/) | fork of [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) |
| [XeStrata](https://github.com/akapug/XeStrata), [five branches of ours](https://github.com/akapug/XeStrata/branches) | Intel Arc Pro B70 (one of them: RTX 30 series) | many agents at once on Qwen3.8 Flash-Next, experimental. [Results](b70/many-agents.md) | fork of [MistVVK/XeStrata](https://github.com/MistVVK/XeStrata) |
| [llama.cpp, `sycl-mkl-fa-sinks`](https://github.com/akapug/llama.cpp/tree/sycl-mkl-fa-sinks) | Intel Arc Pro B70 | attention sinks on the fast attention path, and a mask fault fixed. [Patches and logs](b70/llama.cpp-sycl-fa-sinks/) | fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |

## Fixes sent to others

These forks exist only to carry a pull request. Once it is merged, use the original.

| project | our change | state on 2027-01-01 |
|---|---|---|
| [qwengine](https://github.com/akapug/qwengine) (NVIDIA RTX 30 series) | no more invalid numbers while a prompt is read | merged, [#24](https://github.com/satellitedown/qwengine/pull/24) |
| [HyperQwen](https://github.com/akapug/HyperQwen) (NVIDIA Turing) | the drafting check starts on a Quadro RTX 6000 | merged, [#188](https://github.com/syv-ai/HyperQwen/pull/188) |
| [vLLM](https://github.com/akapug/vllm) (Intel and any card) | no device opened by the web process; drafters share one table | open, [#71233](https://github.com/vllm-project/vllm/pull/71233), [#70442](https://github.com/vllm-project/vllm/pull/70442) |
| [Superfluid](https://github.com/akapug/superfluid) | tool calls keep their special marks | open, [#293](https://github.com/basecompute/superfluid/pull/293) |
| [inference-optimization-playbook](https://github.com/akapug/inference-optimization-playbook) | our results added to its tables | open, [#3](https://github.com/alesha-pro/inference-optimization-playbook/pull/3) |
| [inference-optimisation-skill](https://github.com/akapug/inference-optimisation-skill) | forecast first, limits by part, shared machines | open, [#25](https://github.com/sybil-solutions/inference-optimisation-skill/pull/25) |
