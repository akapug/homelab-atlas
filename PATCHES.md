# Patches and tools, by hardware

Every patch and tool in this repo, grouped by the hardware it needs, then by the software you run.
Each entry says what goes wrong without it (the symptom you would see), who it is for, what we
measured and where this repo shows it, and how to apply it, check it and undo it.

Everything here was measured on [our machines](#our-machine). Where an entry says **untested**, we
have not run it on that hardware, and the entry says why it may or may not carry over. The words used here, and in
the rest of the repo, are in the [GLOSSARY](GLOSSARY.md).

Whole engines with our changes, and the forks behind our pull requests: [FORKS.md](FORKS.md).

## Words used here

- **vLLM** and **llama.cpp**: the two programs ("engines") that load a model onto the GPU and answer
  requests over HTTP. vLLM is written in Python; llama.cpp is C++ and runs GGUF model files.
- **llm-scaler**: Intel's Docker image of vLLM for Arc GPUs. The vLLM patches here are written for its
  version `intel/llm-scaler-vllm:0.26.0-b2` (vLLM 0.26.1.dev0+g568afb3a1).
- **XPU**: what PyTorch and vLLM call an Intel GPU. **SYCL**: the programming layer that llama.cpp's
  Intel backend is written in. **Xe2**: the GPU generation of the Arc Pro B70 (Battlemage).
- **Stream**: one request being answered; "4 streams" means four at once. **tok/s**: tokens (word
  pieces) generated per second, summed over all streams.
- **Speculative decoding, MTP**: the model cheaply guesses a few next tokens ("drafts") and checks them
  all in one pass. Qwen3.5-family models carry a small guessing layer of their own, the MTP
  (multi-token prediction) head. "MTP 3" means three drafts a step.
- **Tool call**: the model asking the client to run something (read a file, run a command). An **agent
  client** such as Claude Code works through tool calls.
- **Proxy**: Claude Code speaks Anthropic's API; vLLM and llama.cpp speak OpenAI's. A proxy
  translates between the two.
- **KV cache, window**: the GPU memory that holds the conversation so far; the window is how many
  tokens of it one request may use.

## Four kinds of change

| kind | what it means for you | entries |
|---|---|---|
| **Any GPU** | It changes the serving software's own code or a model's chat template, not GPU code, so your GPU does not decide whether it applies: your software version does. We measured every one on Intel only. | `strict-tools`, `length-finish`, `effort-template`, `draft-vocab`, llama.cpp `0015` and `0016` |
| **Intel only** | It changes Intel GPU kernels, an Intel-only code path, or works around Intel's `xe` kernel driver. | `fix-699`, `inc-q40`, xe-serve #179 and #180 (upstream), llama.cpp `0001`-`0014`, `0017`, `0018`, `sycl-graph-multi-device`, two driver settings, the DeltaNet check |
| **Host CPU** | It depends on the CPU the model server runs beside, not on the GPU. | `serving-cpu-guard` |
| **No GPU needed** | Tools that measure or check: they talk to a server over HTTP or read files. | `agent-eval`, `bench/`, `autoround-dequant-check`, `draft-vocab-build` |

## Index

| entry | kind | software it needs | measured on | details |
|---|---|---|---|---|
| [`strict-tools.py`](b70/vllm-xpu/strict-tools.py) | any GPU | llm-scaler 0.26.0-b2's vLLM, the `qwen3_coder` tool parser | B70 | [section 1](#strict-toolspy-tool-names-the-model-cannot-get-wrong) |
| [`length-finish.py`](b70/vllm-xpu/length-finish.py) | any GPU | llm-scaler 0.26.0-b2's vLLM, or vLLM 0.31.0 (non-streaming half only) | B70; RTX 3090 Ti | [section 1](#length-finishpy-a-cut-off-tool-call-says-it-was-cut-off) |
| [`effort-template.py`](b70/vllm-xpu/effort-template.py) | any GPU | Qwen3.8-27B served by vLLM | B70 | [section 1](#effort-templatepy-qwen38-accepts-the-usual-effort-words) |
| [`draft-vocab.py`](b70/vllm-xpu/draft-vocab.py), its lists and [`draft-vocab-build.py`](b70/vllm-xpu/draft-vocab-build.py) | any GPU | llm-scaler 0.26.0-b2's vLLM or vLLM 0.31.0 CUDA, a Qwen MTP head | B70; RTX 3090 Ti | [section 1](#draft-vocabpy-cheaper-drafts-for-speculative-decoding) |
| [`3090-ti/vllm-cuda/Dockerfile`](3090-ti/vllm-cuda/Dockerfile) | any NVIDIA GPU vLLM supports | Docker, vLLM's official 0.31.0 CUDA image (pinned by digest) | RTX 3090 Ti | [the 3090 Ti entry](3090-ti/#qwen38-27b-on-vllm-cuda-about-104-toks) |
| llama.cpp [`0015`, `0016`](b70/llama.cpp-sycl/patches/) | any GPU | llama.cpp `94256114c2`, MTP speculation | B70 (SYCL) | [section 1](#llamacpp-0015-and-0016-speculative-decoding-that-keeps-to-its-limits) |
| [`fix-699.py`](b70/vllm-xpu/fix-699.py) | Intel only | llm-scaler 0.26.0-b2, int4, compiled mode | B70 | [section 2](#fix-699py-compiled-mode-starts) |
| [`inc-q40.diff`](b70/vllm-xpu/inc-q40.diff) or [`inc-q40.py`](b70/vllm-xpu/inc-q40.py) | Intel only | llm-scaler 0.26.0-b2, an AutoRound int4 checkpoint | B70 | [section 2](#inc-q40-autoround-int4-checkpoints-on-the-fast-kernels) |
| `--max-num-batched-tokens 2048` | Intel only (`xe` driver) | vLLM, very long prompts | B70 | [section 2](#setting-long-prompts-without-an-engine-reset) |
| engine-reset watch | Intel only (`xe` driver) | vLLM | B70 | [section 2](#setting-a-model-load-that-hangs-with-no-error) |
| [`gdn-mixed-batch/`](b70/vllm-xpu/gdn-mixed-batch/) | Intel only | llm-scaler 0.26.0-b2's kernels, a DeltaNet model with MTP | B70 | [section 2](#gdn-mixed-batch-a-check-for-the-deltanet-kernel-bug) |
| xe-serve [#179](https://github.com/SergiioB/xe-serve/pull/179) and [#180](https://github.com/SergiioB/xe-serve/pull/180) (upstream, merged 2026-12-19) | Intel only | xe-serve v0.17.0 or newer, any model with prefix caching (measured on Qwen4-35B-A3B) | B70 | [section 2](#xe-serve-two-host-copy-changes-upstream-since-v0170) |
| llama.cpp [`0001`-`0014`, `0017`, `0018`](b70/llama.cpp-sycl/patches/) (`0009` adds tests only) | Intel only | llama.cpp `94256114c2` with SYCL, a GGUF model | B70 | [section 3](#3-intel-arc-pro-b70-with-llamacpp) |
| llama.cpp SYCL for ternary Bonsai: [`patches/`](b70/llama.cpp-sycl-bonsai/patches/) 0001-0019 or [`patches-hybrid/`](b70/llama.cpp-sycl-bonsai/patches-hybrid/) 0001-0022 | Intel only | PrismML's llama.cpp fork at PR #235's head or at PR #294's merge, a PTQ1_0 GGUF | B70 | [section 3](#ternary-bonsai-on-prismmls-fork) |
| llama.cpp SYCL attention sinks and broadcast-mask fix: [`patches/`](b70/llama.cpp-sycl-fa-sinks/patches/) 0001-0002, branch [akapug/llama.cpp `sycl-mkl-fa-sinks`](https://github.com/akapug/llama.cpp/tree/sycl-mkl-fa-sinks) | Intel only | upstream llama.cpp `a34de8618b25` with SYCL; a model with attention sinks (Flint, gpt-oss) for the speed-up | B70 | [section 3](#attention-sinks-on-upstream-llamacpp) |
| `-sm layer` and `-ot` balanced per card | Intel only (measured) | llama.cpp SYCL b12004 on two cards, a MoE model | two B70s | [section 3](#setting-two-b70s-keep-layer-split-and-balance--ot-per-card) |
| [`sycl-graph-multi-device.patch`](b70/sycl-graph-multi-device.patch) | Intel only | llama.cpp `e574a17b0` with SYCL, two or more Intel GPUs | two B70s | [section 3](#sycl-graph-multi-devicepatch-sycl-graphs-on-two-or-more-gpus) |
| [`sycl-small-k-batched-mul-mat.patch`](b70/sycl-small-k-batched-mul-mat.patch) | Intel only | llama.cpp `59b716523f` with SYCL, a model with small-K batched mat-muls (Qwen4-35B-A3B) | B70 | [section 3](#sycl-small-k-batched-mul-matpatch-one-launch-for-thousands-of-tiny-mat-muls) |
| [`serving-cpu-guard.sh`](b70/vllm-xpu/serving-cpu-guard.sh) | host CPU | a CPU with two CCDs, vLLM in Docker, systemd | Ryzen 9 9950X3D | [section 4](#serving-cpu-guard-keep-other-work-off-the-servers-ccd) |
| [`agent-eval/`](b70/agent-eval/) | no GPU needed | an OpenAI-compatible server, a proxy, Docker | two B70s | [section 6](#agent-eval-can-a-local-model-finish-real-repository-work) |
| [`bench/`](b70/bench/) | no GPU needed | llama-server or an OpenAI-compatible server | B70 | [section 6](#bench-the-measurements-behind-the-numbers) |
| [`autoround-dequant-check.py`](b70/vllm-xpu/autoround-dequant-check.py) | no GPU needed | Python with numpy | CPU | [section 6](#autoround-dequant-checkpy-is-a-4-bit-checkpoint-sound) |
| [`recipe-maker/`](recipe-maker/) | no GPU needed | Python 3 and node, standard library only | our own boxes: RTX 3090 Ti, Quadro RTX 6000 + Optane, Arc Pro B70, EPYC CPU-only | [section 6](#recipe-maker-plan-a-moe-layout-before-you-run-it) |
| [`tail-trainer/`](tail-trainer/): a LoRA on the last blocks of a MoE GGUF, checked against llama.cpp, exported as a llama.cpp adapter | per card (any torch backend) | stock llama.cpp (CPU, to dump), torch + gguf-py | RTX 6000, MI25 | [section 7](#tail-trainer-a-lora-on-the-last-blocks-of-any-moe-gguf) |
| [`tail-portable/`](tail-portable/): torch builds and install scripts per card, an op probe, an XPU wrong-result repro | per card (Intel, NVIDIA, AMD) | torch 2.10-2.15+xpu, 2.9.1+cu126, TheRock 2.11 for gfx900 | B70, RTX 6000, MI25 (1080 Ti install only) | [section 7](#7-pytorch-on-older-and-other-cards-which-torch-build-works) |
| `amdgpu` cold-boot wait (`psp_v3_1.c`) | AMD Vega 10 only | Ubuntu kernel 6.8 `amdgpu`, rebuilt | MI25 | [the MI25 entry](mi25/README.md#the-card-and-the-stack) |
| [`pptable.sh`](mi25/qwen4-35b-a3b/pptable.sh) + [`mi25-power.service`](mi25/qwen4-35b-a3b/mi25-power.service): a soft PowerPlay table that lifts a 110 W vBIOS cap to 180 W, no flash, AVFS turned back on | AMD Vega 10 only | `amdgpu` with sysfs `pp_table`, [upp](https://github.com/sibradzic/upp), root | MI25 | [Qwen4 on the MI25](mi25/qwen4-35b-a3b.md#180-w-without-a-flash) |
| ik_llama.cpp changes: expert and dense rows per NUMA node, no host weights, in-place ops follow their target, CUDA and Vulkan in one process, a bank device per layer, expert pre-binding, tier-concurrent expert reads, NUMA-local expert sharding, attention sinks on Pascal | [akapug/ik_llama.cpp](https://github.com/akapug/ik_llama.cpp) branches | ik_llama.cpp, MoE models with experts on the CPU | 2x EPYC 7601 with a GTX 1080 Ti and an MI25; 2x Xeon Gold 5215 with an RTX 6000 | [moe-offload, engine changes](moe-offload/README.md#engine-changes) |

## Our machine

Our own boxes; the [README](README.md#the-hardware) has the full table. The B70 numbers in sections 1-4 come from the
configuration below. If yours matches, this is what they were measured on.

- **The B70 model server, until 2026-10-07**: an AMD Ryzen 9 9950X3D (AM5) with two Intel Arc Pro B70 (32 GB each), on Linux
  with the kernel's `xe` driver. Since 2026-10-07 the two B70s sit in a Threadripper 3960X box (TRX40, 128 GB DDR4),
  which served Qwen3.8 Flash-Next and Ornith-1.5-35B-A3B one per card until 2026-10-24 and Flash-Next across both
  since ([the B70 entry](b70/)); the Ryzen box now holds an
  [RTX 3090 Ti](3090-ti/). Back then: vLLM runs from `intel/llm-scaler-vllm:0.26.0-b2` in Docker, one model
  per card, both in eager mode (no compiled graphs), with an fp8 KV cache, 8 requests at a time and
  MTP 3:
  - Qwen3.8-27B (dense), from the AutoRound int4 checkpoint through `inc-q40`, a 212,992-token window,
    with `draft-vocab`, `strict-tools`, `length-finish` and `effort-template`;
  - Qwen3.6-35B-A3B (mixture of experts, about 3B active per token), BF16 quantized to int4 at load,
    its full 262,144-token window, with `draft-vocab`, `strict-tools` and `length-finish`;
  - `serving-cpu-guard` on the host, because the same machine also runs builds and tests.
- **An NVIDIA Quadro RTX 6000** (24 GB, Turing) with 256 GB of Optane PMem in an HP Z8 G4: big MoE models through
  our ik_llama.cpp fork ([its entry](rtx-6000/)).
- **An NVIDIA GTX 1080 Ti** (11 GB, Pascal) and an **AMD Radeon Instinct MI25** (16 GB, Vega 10) in a two-socket
  EPYC 7601 server with 1 TB of DRAM: [the 1080 Ti](1080-ti/), [the MI25](mi25/), [the CPUs alone](epyc-cpu/).
  None of the section 2-4 patches applies to them.
- **The client**: Claude Code, reaching the local models through an Anthropic-to-OpenAI proxy (a fork
  of [CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI)).

## 1. Any GPU: serving-software and chat-template fixes

These change vLLM's or llama.cpp's own code, or a model's chat template, so the GPU underneath does
not decide whether they apply. We ran them only on the B70.

### Before you patch vLLM

The vLLM patches are Python scripts that edit files inside the vLLM install, in the image's
`site-packages` folder (`/opt/venv/lib/python3.12/site-packages` in llm-scaler 0.26.0-b2). Every
script:

- checks that each file's code is exactly what it expects before writing it, and otherwise stops with
  an error, so where another vLLM version's code differs it refuses rather than guesses;
- saves the original as `<file>.orig` the first time, and always patches from that copy, so running it
  twice is safe;
- is undone by copying the `.orig` file back.

After patching, delete the stale compiled copies (`find vllm -name '*.pyc' -delete`), then start
`vllm serve`. Edits made inside a running container are lost when the container is removed, so make
them in the image you serve from. The usual Docker way is a Dockerfile in your copy of this repo:

```dockerfile
FROM intel/llm-scaler-vllm:0.26.0-b2
COPY b70/vllm-xpu /atlas
RUN cd /opt/venv/lib/python3.12/site-packages \
 && python3 /atlas/length-finish.py vllm/entrypoints/openai/chat_completion/serving.py \
 && python3 /atlas/strict-tools.py vllm/tool_parsers/structural_tag_registry.py \
 && python3 /atlas/draft-vocab.py vllm/model_executor/models/qwen3_5_mtp.py \
 && python3 /atlas/inc-q40.py vllm/model_executor/layers/quantization/inc/schemes \
 && python3 /atlas/fix-699.py vllm/model_executor/layers/quantization/sym_int4.py \
 && find vllm -name '*.pyc' -delete
```

```bash
docker build -t llm-scaler-vllm:0.26.0-b2-atlas .
```

Our own servers run a copy of the image's files rather than a rebuilt image, so this Dockerfile is the
standard route, not the one our numbers came from. Leave out the lines you do not want: each patch
is also listed on its own below. How to start the image on your GPU is in Intel's
[llm-scaler](https://github.com/intel/llm-scaler) documentation; the `vllm serve` flags we use are in
[the vLLM notes](b70/vllm-xpu/README.md#apply).

### `strict-tools.py`: tool names the model cannot get wrong

- **Symptom.** Now and then a tool call names a tool that does not exist, and the client rejects it.
  We saw a Qwen model call a tool named ``Bash` `` (the real name plus a stray backtick and a newline).
- **For.** Any GPU: the file it edits is vLLM's tool-call code. vLLM as in llm-scaler 0.26.0-b2; other
  vLLM versions are untested. Models served with `--enable-auto-tool-choice --tool-call-parser
  qwen3_coder`, as both of ours are; other tool parsers are untested. Clients that send tools with
  `tool_choice: "auto"` and never mark a tool `"strict": true`, as Claude Code through a proxy does.
- **What it does.** With `VLLM_STRICT_TOOLS_AUTO=1`, once the model starts a tool call, a grammar lets
  it write only a declared tool's name, and arguments that fit that tool's schema. Ordinary text and
  thinking stay free.
- **Measured.** Claude Code's ~120 tools compile into the grammar in 0.8 s; applying it costs under
  1 ms a step on the B70. A tool whose schema the grammar library cannot read keeps its name
  constrained and its arguments free, so one odd schema never fails a request.
  ([vLLM notes, section 4](b70/vllm-xpu/README.md#4-tool-calls-from-agent-clients-strict-toolspy-length-finishpy))
- **Apply.** In site-packages: `python3 strict-tools.py vllm/tool_parsers/structural_tag_registry.py`,
  then `export VLLM_STRICT_TOOLS_AUTO=1` before `vllm serve`.
- **Check.** `grep -c 'strict-tools patch' vllm/tool_parsers/structural_tag_registry.py` prints `2`;
  [`constrained-probe.py`](b70/bench/constrained-probe.py) still gets a tool call back. The server log
  names any tool whose schema was refused (`strict-tools: tool ... keeps its name constrained`).
- **Undo.** Unset `VLLM_STRICT_TOOLS_AUTO` (the patched file then behaves as before), or copy
  `structural_tag_registry.py.orig` back.

### `length-finish.py`: a cut-off tool call says it was cut off

- **Symptom.** When a reply runs out of its output limit (`max_tokens`) in the middle of a tool call,
  the client gets what looks like a finished tool call with broken JSON, and Claude Code fails the
  call instead of continuing. We hit it with Qwen3.8-27B on a turn that used exactly its 16,000 output
  tokens.
- **For.** Any GPU, any model that makes tool calls. vLLM as in llm-scaler 0.26.0-b2. Upstream vLLM's
  main branch already reports `length` for streamed replies, but not for non-streamed ones when we
  checked.
- **What it does.** Reports `finish_reason: "length"` whenever the output limit ended the reply, as
  OpenAI's API does, even if a tool call was under way. It has no switch: it changes only what a
  length stop is called.
- **Measured.** [`length-cut-check.py`](b70/bench/length-cut-check.py) forces the cut: `tool_calls`
  before the patch, `length` after.
  ([vLLM notes, section 4](b70/vllm-xpu/README.md#4-tool-calls-from-agent-clients-strict-toolspy-length-finishpy))
- **Also needed.** A proxy that turns OpenAI finish reasons into Anthropic stop reasons must let
  `length` win over a tool call it has already seen, or it hides the stop again.
- **Apply.** In site-packages:
  `python3 length-finish.py vllm/entrypoints/openai/chat_completion/serving.py`.
- **Check.** `python3 length-cut-check.py 8000 <served model name>` prints `finish_reason=length`.
- **On vLLM 0.31.0** the streaming half is already upstream: the script says `already upstream` for it, patches the
  non-streaming half, and leaves one marker instead of two. The [3090 Ti image](3090-ti/vllm-cuda/Dockerfile) applies
  it this way.
- **Undo.** Copy `serving.py.orig` back.

### `effort-template.py`: Qwen3.8 accepts the usual effort words

- **Symptom.** Every request from Claude Code or an OpenAI-style client fails with HTTP 400,
  "Unexpected reasoning effort high". Qwen3.8-27B's chat template (the file that turns a conversation
  into the model's input text) accepts `reasoning_effort` only as `xhigh`, `medium` or `low`, and
  those clients send `high`.
- **For.** Any GPU. Qwen3.8-27B (Qwen3.6-35B-A3B's template has no such check). Engines that pass
  `reasoning_effort` into the template: vLLM does. The llama-server builds measured in this repo did
  not, so they never showed the error; the script reads a Hugging Face model folder's
  `chat_template.jinja`, not a template inside a GGUF file.
- **What it does.** Writes a copy of the template that maps `high` and `max` to `xhigh`, `minimal` and
  `none` to `low`, and an empty value to the default. Nothing else changes.
- **Result.** Requests that send `high` are answered; in use on our Qwen3.8-27B server since vLLM
  replaced llama.cpp there.
  ([vLLM notes, "If you are coming from llama-server"](b70/vllm-xpu/README.md#if-you-are-coming-from-llama-server))
- **Apply.** `python3 effort-template.py /path/to/Qwen3.8-27B-checkpoint qwen38-effort.jinja`, then
  `vllm serve ... --chat-template qwen38-effort.jinja`.
- **Check.** A request that sends `high` is answered:

  ```bash
  curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "qwen3.8-27b", "reasoning_effort": "high", "max_tokens": 50,
         "messages": [{"role": "user", "content": "Say hi."}]}'
  ```
- **Undo.** Serve without `--chat-template`.

### `draft-vocab.py`: cheaper drafts for speculative decoding

- **Symptom.** No error: speculative decoding is just slower than it needs to be. Each extra draft cost
  Qwen3.8-27B ~5.5 ms on a B70, most of it spent reading the full 248,320-token output layer
  (2.54 GB, unquantized) to pick one token.
- **For.** Any GPU in principle (it edits vLLM's model code, not GPU code); measured on the B70 only.
  vLLM as in llm-scaler 0.26.0-b2. Qwen3.5-family models drafting with their own MTP head
  (`"method": "qwen3_5_mtp"`): Qwen3.8-27B and Qwen3.6-35B-A3B here. It pays most where one stream is
  limited by memory bandwidth and the output layer is large and unquantized, as on the B70. vLLM shares
  the target's output layer with MTP drafters in general, so other large-vocabulary models may carry
  the same cost; untested.
- **What it does.** With `VLLM_DRAFT_VOCAB` naming a list of token ids, the drafter scores only those
  tokens. The model still checks every draft against its full vocabulary, so the output does not
  change; a token missing from the list costs a rejected draft, not a wrong answer.
- **Measured.** One stream: Qwen3.8-27B 59.5 → 74.6 tok/s (+25 %), Qwen3.6-35B-A3B 147.4 → 189.8
  (+29 %), with the same tokens accepted per step.
  ([vLLM notes, section 3](b70/vllm-xpu/README.md#3-a-smaller-vocabulary-for-the-mtp-drafter-draft-vocabpy))
- **The lists.** [`qwen38-freq32k.txt`](b70/vllm-xpu/draft-vocab/qwen38-freq32k.txt) (50,521 ids, for
  Qwen3.8-27B) and [`qwen36moe-freq32k.txt`](b70/vllm-xpu/draft-vocab/qwen36moe-freq32k.txt) (50,528
  ids, for Qwen3.6-35B-A3B). A list belongs to one tokenizer. For another model, build one with
  [`draft-vocab-build.py`](b70/vllm-xpu/draft-vocab-build.py) from text like what the model will write
  (ours: about 10 million tokens of our own code, docs and CI logs); it prints how much of the model's
  own output each list size covers.
- **Apply.** In site-packages: `python3 draft-vocab.py vllm/model_executor/models/qwen3_5_mtp.py`, then
  `export VLLM_DRAFT_VOCAB=/path/to/qwen38-freq32k.txt` before `vllm serve`.
- **Check.** The server logs `draft vocab: 50521 of 248320 tokens` at its first draft.
  [`spec-step-cost.sh`](b70/bench/spec-step-cost.sh) shows the shorter step.
- **Undo.** Unset `VLLM_DRAFT_VOCAB` (the patched file then behaves as before), or copy
  `qwen3_5_mtp.py.orig` back.

### llama.cpp `0015` and `0016`: speculative decoding that keeps to its limits

- **Symptom.** With MTP speculation in llama-server, more drafts help one stream and sink several: at
  3 drafts, 4 streams fell to 2.8 tok/s on the B70. Separately, the MTP drafter drafted up to
  `--spec-draft-n-max` tokens for every request, ignored the smaller per-request limit the server sets,
  and threw the rest away.
- **For.** Any GPU backend: they change llama.cpp's shared speculative-decoding and server code
  (`common/`, `tools/server/`), not a GPU backend. They apply on their own to the same llama.cpp commit,
  `94256114c2` (checked with `git apply --check`). Measured only with SYCL on the B70, whose fast
  small-batch kernels stop at a fixed width; other backends change speed at other batch sizes, so the
  best cap may differ there; untested.
- **What they do.** `0015` makes the MTP drafter stop at either limit, as the simple drafter already
  does. `0016` adds `--spec-batch-max N`: each active request drafts at most N / requests - 1 tokens,
  so a step never checks more than N tokens. 0, the default, keeps the old behaviour.
- **Measured.** `0015`: 4 streams 80.0-80.6 → 87.0-87.5 tok/s. `0016` with N = 8: one stream drafts 3
  (43.7 tok/s, against 34.6 with 1 draft) while 4 streams keep 87.3.
  ([llama.cpp notes](b70/llama.cpp-sycl/README.md))
- **Upstream.** `0015` fixes the same bug as the open draft
  [ggml-org/llama.cpp#28473](https://github.com/ggml-org/llama.cpp/pull/28473).
- **Apply.** On the B70, [`build.sh`](b70/llama.cpp-sycl/build.sh) applies them with the rest. On
  another backend, apply just these two and build as you normally would:

  ```bash
  git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
  git checkout 94256114c229674ef96e76eb2dea596e65b43818
  git apply /path/to/homelab-atlas/b70/llama.cpp-sycl/patches/001[56]-*.patch
  ```

  Serve with `--spec-type draft-mtp --spec-draft-n-max 3 --spec-batch-max N`. On the B70 we use N = 16
  (8 before patch `0018` widened the fast kernels); the right N on another backend is untested.
- **Check.** `llama-server --help` lists `--spec-batch-max`;
  [`decode-streams.py`](b70/bench/decode-streams.py) at 1 and 4 streams.
- **Undo.** Leave out `--spec-batch-max`, or build without the patches.

### Claude Code on a local model: settings, not patches

What we had to set for Claude Code to run on a local model through a proxy, on any GPU:

- the proxy must read the model's thinking from `reasoning` (vLLM's name) as well as
  `reasoning_content`, or the stream goes silent while the model thinks and Claude Code gives up;
- cap thinking with vLLM's per-request `thinking_token_budget` (we use 8192 as a runaway guard);
- map Claude Code's own model names to the local model in the proxy;
- read the window from vLLM's `/v1/models` (`max_model_len`), so Claude Code compacts in time.

Details: [Claude Code on it](b70/qwen36-35b-a3b.md#claude-code-on-it) and
[coming from llama-server](b70/vllm-xpu/README.md#if-you-are-coming-from-llama-server).

### Setting: close the thinking at 10k tokens, then let the model answer

- **Symptom.** On hard problems a reasoning model loops inside its thinking until the token cap and never answers.
  Raising the cap mostly buys more loop.
- **For.** Any GPU, any engine that can continue a reply; measured with vLLM on two B70s with Inkling 2 Mini. When a
  reply stops on length while still in its thinking block, send one more request with the reply so far plus the
  model's own end-of-thinking markers, `continue_final_message: true`, `add_generation_prompt: false` and
  `max_tokens` 2,048 (keep the same tools). In an agent harness this belongs where the client sees
  `finish_reason: "length"` on a reply that holds only thinking.
- **Measured.** LiveCodeBench, 104 problems, greedy: effort high 53.8 % -> **64.4 %** with the close at 10k (+9.6 points
  against effort low's 54.8 %, p 0.031) at 1.27x low's tokens; a 31.5k cap instead gave 58.7 % at 3.12x. 6k and 14k
  closes score lower than 10k. [Details](b70/inkling-2-mini.md#quality-is-the-b70-stack-the-model)
- **Check, undo.** Count the replies that end on length inside thinking before and after; to undo, drop the second
  request. We have measured it one request at a time, not yet inside the pool's agent traffic.

### llama.cpp: Inkling 2 Mini's NVFP4 GGUFs need 690b87d88 or newer

- **Symptom.** A mainline NVFP4 GGUF of Inkling 2 Mini (unsloth's UD-Q4_K_XL) loads and writes fluent-looking noise:
  38 % top-1 agreement with the official weights on llama.cpp e58e0c7f7.
- **Fix.** Upstream: the loop-slot scale bug fixed by 690b87d88 (#32704). Bisected on an RTX 3090 Ti: the parent
  commit at 58.9 % top-1 (KL 1.879), the fix at 99.0 % (KL 0.0032). The converter change #33062 is not the cause.
- **Check.** `llama-perplexity --kl-divergence` against a conversion of the official checkpoint; top-1 well under 95 % on
  code means the old build.

## 2. Intel Arc Pro B70 with vLLM

For Intel GPUs only, with `intel/llm-scaler-vllm:0.26.0-b2`. Read
[Before you patch vLLM](#before-you-patch-vllm) first. Full notes:
[`b70/vllm-xpu/`](b70/vllm-xpu/README.md).

Newer (2026-11-27), not on that image: the Inkling 2 Mini pool runs vLLM nightly for XPU (0.34.0rc1.dev1133) with
[mgaruccio/vllm-inkling2-xpu](https://github.com/mgaruccio/vllm-inkling2-xpu) at 2e9d28b and vLLM PR #69186, fp8 K/V,
prefix caching on and the draft head at k=7; flags and what each setting is worth are on
[the pool page](b70/inkling-2-mini.md#the-two-b70-pool). No patch of ours is in that stack.

### `fix-699.py`: compiled mode starts

- **Symptom.** vLLM stops at startup in compiled mode (without `--enforce-eager`) whenever int4 is on
  (`--quantization sym_int4`, or AutoRound through `inc-q40`): `torch.compile` refuses a logging call
  inside the traced code. Only eager mode starts.
  ([intel/llm-scaler#699](https://github.com/intel/llm-scaler/issues/699))
- **For.** Intel only; llm-scaler 0.26.0-b2; any model. Only if you want compiled mode: Intel says XPU
  graphs are not supported yet ([#698](https://github.com/intel/llm-scaler/issues/698)), and our own
  servers run eager.
- **Measured.** Qwen3.8-27B, one stream at ~1.5k tokens of context, compiled with XPU graphs against
  eager: 32.8 against 26.0 tok/s without speculation, 60.4 against 57.1 with MTP 3; at ~16k with
  MTP 3, 56.1 against 47.9.
  ([vLLM notes, section 1](b70/vllm-xpu/README.md#1-compiled-mode-remove-two-log-calls-llm-scaler-699))
- **Apply.** In site-packages: `python3 fix-699.py vllm/model_executor/layers/quantization/sym_int4.py`.
  Serve with `VLLM_XPU_ENABLE_XPU_GRAPH=1` and without `--enforce-eager`; graph capture takes 3-4
  minutes before `/health` answers.
- **Check.** `grep -c 'issue 699' vllm/model_executor/layers/quantization/sym_int4.py` prints `2`, and
  the server starts in compiled mode.
- **Undo.** Copy `sym_int4.py.orig` back, or keep it and serve with `--enforce-eager` (the patch only
  removes two log lines).

### `inc-q40`: AutoRound int4 checkpoints on the fast kernels

- **Symptom.** An AutoRound int4 checkpoint (a model downloaded already quantized to 4 bits) answers
  correctly but slowly, 14-17 tok/s at one stream; in compiled mode with XPU graphs and MTP together it
  answers with garbage from the first token.
- **For.** Intel only; llm-scaler 0.26.0-b2. Checkpoints whose `config.json` has, under
  `quantization_config`, `"bits": 4`, `"group_size": 128`, `"sym": true` and
  `"packing_format": "auto_round:auto_gptq"`, such as
  [`Frozenlock/Qwen3.8-27B-int4-AutoRound`](https://huggingface.co/Frozenlock/Qwen3.8-27B-int4-AutoRound).
  Layers stored any other way keep the stock path. Other models, other group sizes and AWQ packing are
  untested. A checkpoint with 8-bit layers (`Pilcothink/Qwen3.8-27B-MixedInt4-AutoRound`) does not load
  on this image, patched or not.
- **What it does.** Such a checkpoint already holds the 4-bit format of the image's fast `sym_int4`
  kernels, stored in a different order. The patch reorders two tensors after load and runs the layers
  on those kernels.
- **Measured.** Qwen3.8-27B, one stream: eager 54.4 tok/s (~3.5x the stock path); compiled with XPU
  graphs and MTP 3, 61.2-61.5 at ~1.5k and 58.6 at ~16k; 351.4 at 8 streams. 41 of 41 exact on our
  test-log eval. An 18 GB download instead of 56 GB for BF16.
  ([vLLM notes, section 2](b70/vllm-xpu/README.md#2-autoround-int4-checkpoints-on-the-fast-kernels-inc-q40))
- **Apply.** In site-packages: `patch -p1 < /path/to/inc-q40.diff`, or
  `python3 inc-q40.py vllm/model_executor/layers/quantization/inc/schemes` (which keeps `.orig`
  copies). Serve the checkpoint with no `--quantization` flag. Compiled mode also needs `fix-699.py`,
  since the layers now run through the same int4 code.
- **Check.** `grep -l INCXPUQ40LinearMethod vllm/model_executor/layers/quantization/inc/schemes/*.py`
  lists two files, and one-stream decode ([`decode-vllm.py`](b70/bench/decode-vllm.py)) is in the 50s
  or 60s of tok/s, not the teens.
- **Undo.** `VLLM_INC_XPU_Q40=0` restores the stock path without unpatching; `patch -R -p1 <
  inc-q40.diff` or the `.orig` copies remove it.

### Setting: long prompts without an engine reset

- **Symptom.** A very long prompt kills the server (we saw it at ~180k tokens of context), and the
  kernel log shows `GT0: Engine reset: engine_class=ccs`.
- **Cause.** The `xe` driver kills any GPU job that runs longer than 5 s on these cards, and one vLLM
  step is one job. An 8,192-token chunk of prompt over ~180k tokens of context took longer.
- **For.** Intel GPUs on the `xe` driver, with vLLM; any model with a long window.
- **The setting.** `--max-num-batched-tokens 2048`. Measured: prompts at 104k, 146k, 188k and 229k
  tokens answered with no reset, and our Qwen3.8-27B has served a 212,992-token window with it since.
  Whether 2,048 is slower to read a prompt than 8,192 has not been timed. The limit itself is a root
  setting per boot, up to 10,000 ms:
  `/sys/class/drm/card<N>/device/tile0/gt0/engines/ccs/job_timeout_ms`; we keep the default.
  ([vLLM notes](b70/vllm-xpu/README.md#a-213k-token-window-the-xe-drivers-job-time-limit-sets-the-prefill-chunk))
- **Check.** `journalctl -k -b | grep 'Engine reset'` (as root or a member of `adm`) prints nothing new
  after a long request.
- **Undo.** Raise the value again.

### Setting: a model load that hangs with no error

- **Symptom.** vLLM never finishes loading and `/health` never answers, with nothing in vLLM's own
  log. The kernel log shows `Engine reset: engine_class=bcs` for the card. We saw it in about 1 of 20
  loads.
- **For.** Intel GPUs on the `xe` driver, with vLLM.
- **What we do.** Our launcher counts engine resets for its own card's PCI address in
  `journalctl -k -b` (readable without root by the `adm` group) and exits when a new one appears, so
  systemd restarts it. A health-check timeout catches it too, only much later. This is a method, not a
  file in this repo. ([The MoE notes](b70/qwen36-35b-a3b.md#a-load-can-hang-silently-watch-the-kernel-log))
- **Check.** `journalctl -k -b | grep 'Engine reset'` during a load that seems stuck.

### `gdn-mixed-batch/`: a check for the DeltaNet kernel bug

- **What it is.** A test, not a fix.
  [vllm-xpu-kernels#552](https://github.com/vllm-project/vllm-xpu-kernels/pull/552) (open) fixes an
  out-of-bounds write in Intel's DeltaNet kernel for batches that mix speculative and ordinary requests.
  This runs that pull request's test against the kernels in your image.
- **For.** Intel only; the kernels in llm-scaler 0.26.0-b2; models with DeltaNet layers
  (Qwen3.8-27B, Qwen3.6-35B-A3B) served with MTP.
- **Measured.** With a request's tokens scattered through the batch, 0 of 8 cases matched. With each
  request's tokens together, which is how vLLM builds a batch, 8 of 8 matched bit for bit. So on this
  image vLLM's own batches are not affected, and our 4-way concurrent eval stayed at 41 of 41.
  ([its notes](b70/vllm-xpu/gdn-mixed-batch/README.md))
- **Run.** Inside the image with one GPU visible:
  `python3 run-gdn-mixed.py test_gdn_attn_mixed_adapted.py`. It prints PASS or FAIL per case.

### xe-serve: two host-copy changes, upstream since v0.17.0

Not vLLM, but the other server we run on the B70: SergiioB's [xe-serve](https://github.com/SergiioB/xe-serve).

**Symptom:** with many conversations and a host prefix cache, every other conversation stops decoding while one
conversation's cached prompt is copied to or from the card, because the scheduler thread does the copy itself.

**What changed:** [#179](https://github.com/SergiioB/xe-serve/pull/179) makes a prefix snapshot copy only the K/V
blocks that no stored sibling holds, and a worker thread finishes the capture.
[#180](https://github.com/SergiioB/xe-serve/pull/180) uploads a cached prefix to its slot on a worker while the other
slots decode; the request joins the batch when its upload is done. Both pull requests were merged on 2026-12-19 at
13:21Z; release v0.17.0 (published the same minute) contains both merge commits, so there is nothing to apply: run
v0.17.0 or newer.

**Measured** on one B70 with upstream v0.15.0 plus the two changes (both arms also carried one private request field,
`ignore_eos`, which the fixed schedule needs), Qwen4-35B-A3B XeBit3.6m, int4 KV, 24 slots: one fixed
schedule of real agent traffic 1.177x as fast, same tokens; a sampled agent load 1.21x, 1.20x and 2.11x the decode at
8K, 32K and 128K-token prompts. [The B70 entry](b70/qwen4-35b-a3b.md#our-two-copy-changes-are-in-xe-serve-v0170-merged-2026-12-19).

**Check:** upstream's own test suites (135 of 135 passed with both changes). **Undo:** run v0.16.x or older.

## 3. Intel Arc Pro B70 with llama.cpp

Eighteen patches to llama.cpp, applied together to upstream commit `94256114c2` (2026-09-23) by
[`build.sh`](b70/llama.cpp-sycl/build.sh), which checks that the patched source is exactly the one we
measured. All measured on one B70 with Qwen3.8-27B `UD-Q4_K_XL` (unsloth's GGUF). Together, 4 streams
went from 39.3 tok/s to 64 without speculation and 101 with MTP 3; one stream decodes at 24.4 without
speculation and 44 with it. Full notes: [`b70/llama.cpp-sycl/`](b70/llama.cpp-sycl/README.md).

**For.** Intel GPUs on llama.cpp's SYCL backend, measured on Xe2 only; the XMX patches also need a GPU
with XMX matrix engines. `0015` and `0016` are the exceptions: they change no GPU code and apply on
their own ([section 1](#llamacpp-0015-and-0016-speculative-decoding-that-keeps-to-its-limits)). Other llama.cpp
versions need the patches rebased. None is upstream yet.

### Which patches your model file uses

A GGUF file mixes quantization types; llama-server lists them as it loads (`llama_model_loader: -
type q5_K: ...`). The patches speed up the types and situations below. Numbers are kernel timings
(µs) or decode tok/s on the B70.

| patch | what goes faster | when it matters | measured |
|---|---|---|---|
| `0001` | Q5_K mat-vec | several streams | 1.46x at 4 streams |
| `0002` | IQ4_NL mat-vec | several streams | 1.91x / 3.46x / 6.18x at 2 / 4 / 8 |
| `0003` | flash-attention decode | long context, or 2+ streams | 1.07-1.55x (0.91x at 2k, one stream) |
| `0004` | IQ4_NL, IQ4_XS decode of 4-bit codes | always | IQ4_XS 1.08-1.16x, IQ4_NL 1.24x |
| `0005` | one token from each of several streams, e.g. a DeltaNet layer's output | several streams | Q5_K 320 → 73 µs |
| `0006` | copying a recurrent model's per-stream state | hybrid models (DeltaNet) | one row 20.2 → 3.3 µs |
| `0007` | joining short rows (a DeltaNet convolution state) | hybrid models | 5.7 → 3.2 µs |
| `0008` | IQ4_NL in a faster memory layout (needs `0004`) | IQ4_NL weights | about 3x |
| `0009` | nothing: adds test cases | - | coverage only |
| `0010` | attention when query heads per KV head is 3, 5, 6 or 7 (Qwen3.8-27B: 6) | decode at depth | 1.8-2.4x |
| `0011` | Q5_K on the XMX engines | 3-8 tokens a step (streams or drafts) | 235 → 147 µs at 4 |
| `0012` | Q4_K, Q6_K, IQ4_XS on XMX | 4-8 tokens a step | Q4_K 194 → 115 µs at 4 |
| `0013` | large IQ4_XS weights in an XMX layout | 1-8 tokens a step | 185 → 129 µs at 4 |
| `0014` | Q3_K, IQ3_S on XMX | 3-bit GGUFs | IQ3_S 1,314 → 253 µs at 4 |
| `0015`, `0016` | speculative decoding limits (any backend) | MTP speculation | [section 1](#llamacpp-0015-and-0016-speculative-decoding-that-keeps-to-its-limits) |
| `0017` | IQ4_NL and large IQ4_XS gate/up pairs on XMX | speculation, several streams | 4 streams 86.6-87.3 → 91.2-91.5 tok/s |
| `0018` | XMX for 9-32 tokens a step | speculation at several streams | 4 streams 91.2-91.5 → 100.7-101.6 tok/s |

The XMX patches (`0011`-`0014`, `0017`, `0018`) need `0008` and `0009`. Correctness is checked
against the CPU with `test-backend-ops`; the counts are in the notes.

### Build, check, undo

- **Needs.** git and Intel's oneAPI Base Toolkit in `/opt/intel/oneapi`.
- **Apply.** `./build.sh ~/llama-sycl`: it clones llama.cpp, applies the patches, verifies the source
  and builds `llama-server`. How we serve it:

  ```bash
  llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf --device SYCL0 -ngl 99 -c 163840 --parallel 4 \
    --cont-batching -fa on --ubatch-size 2048 --jinja \
    --spec-type draft-mtp --spec-draft-n-max 3 --spec-batch-max 16
  ```

  With two cards, pin the server to its card by PCI address:
  `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 ONEAPI_DEVICE_SELECTOR=level_zero:<n>`.
- **Check.** `build.sh` prints `patched: ... (tree verified)` and then the path of `llama-server`.
  `test-backend-ops test -b SYCL0 -o MUL_MAT` passes, and
  [`decode-streams.py`](b70/bench/decode-streams.py) gives your own before and after.
- **Undo.** Build upstream llama.cpp without the patches. At run time, `GGML_SYCL_XMX_MMVQ=0` turns the
  XMX path off.

### Ternary Bonsai on PrismML's fork

A separate set, for [PrismML's llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) and its ternary PTQ1_0
models, measured with Ternary Bonsai 2 27B on one B70. Results: [the model page](b70/bonsai-2-27b.md). Notes, per-patch
numbers and upstream status: [`b70/llama.cpp-sycl-bonsai/`](b70/llama.cpp-sycl-bonsai/README.md).

- **For.** PTQ1_0 models on Intel GPUs with PrismML's fork, measured on Xe2 only. Four of the patches are
  ports of ones above (get_rows, concat, two for decode flash attention); the rest are for PTQ1_0 and this model's
  shapes, and most of those would help any Xe2 card.
- **Which set.** `patches/` 0001-0019 apply to PR #235's head `42ce76d019` and give the long-context numbers (plain
  decode 26.9 → 52.9 tok/s, 71.6 with MTP 2, prompt reading 907 tok/s at 49k tokens). `patches-hybrid/` 0001-0022
  apply to the fork at PR #294's merge `a14c7de990`: the same 19, plus three that keep our decode kernel for 1-8
  tokens and give PR #294's XMX path prompt chunks of 9 tokens or more (574-1,231 tok/s at 32-512 tokens, at a cost
  of 6.02 GiB of VRAM). Neither applies to the fork's current `prism` branch, which has since merged overlapping work.
- **Apply.** `b70/llama.cpp-sycl-bonsai/build.sh <dest> hybrid` (or `pr235`): clone, apply, verify the source tree,
  build.
- **Check.** It prints `patched (...): ... (tree verified)`; `test-backend-ops test -b SYCL0 -o MUL_MAT -p ptq1_0`
  passes; `llama-bench` gives your own before and after (`GGML_SYCL_ENABLE_OPT=0` runs PR #235's own kernel).
- **Undo.** Build the fork without the patches. In the hybrid, `GGML_SYCL_DISABLE_XMX=1` keeps PTQ1_0 off XMX.

### Attention sinks on upstream llama.cpp

Two commits on upstream master `a34de8618b25` (b12015), not on the 18 above. Notes, numbers and logs:
[`b70/llama.cpp-sycl-fa-sinks/`](b70/llama.cpp-sycl-fa-sinks/README.md).

- **Symptom.** A model with attention sinks (Flint, gpt-oss) reads long prompts slowly: flash attention with sinks
  at the tested Flint prompt shapes runs the TILE kernel (other sinks shapes can use DPAS or VEC). Separately, a mask
  broadcast over heads or batches faults the GPU
  (`UR_RESULT_ERROR_DEVICE_LOST`) with f16 K/V or gives NaN with q8_0 on the MKL path; llama-server's own masks do
  not hit it.
- **For.** Intel GPUs on llama.cpp's SYCL backend, measured on one B70 (Xe2) only.
- **Apply.** `git am` the two files in [`patches/`](b70/llama.cpp-sycl-fa-sinks/patches/) on `a34de8618b25`, or
  check out the branch. [`build.sh`](b70/llama.cpp-sycl-fa-sinks/build.sh) builds the SYCL library and
  test-backend-ops in llama.cpp's own `full-intel` image.
- **Check.** `test-backend-ops test -b SYCL0 -o FLASH_ATTN_EXT` passes (4,124 of 4,124 on our card);
  with `GGML_SYCL_MKL_FA_DEBUG=1`, the new sinks cases print `MKL`.
- **Undo.** Build without the commits, or set `GGML_SYCL_ENABLE_MKL_FA=0` (sinks then take the kernels they took before).

### `sycl-graph-multi-device.patch`: SYCL graphs on two or more GPUs

Notes and numbers: [`b70/host-submission-bound-decode.md`](b70/host-submission-bound-decode.md).

- **Symptom.** With two or more Intel GPUs, `GGML_SYCL_ENABLE_GRAPH=1` does nothing (the `-v` log says `disabling SYCL
  graphs due to multiple devices`), and `-sm tensor` decodes a MoE at about half of `-sm layer`: one host thread submits
  ~7,300 kernels a token and the GPUs wait for it.
- **For.** llama.cpp's SYCL backend across two or more Intel GPUs, `-sm tensor` most of all. Measured on two B70s with
  Qwen3.8 Flash-Next: tensor-split decode 16.93 -> 38.96 tok/s, layer split 32.20 -> 33.18; prefill and batched decode
  (two or more streams) unchanged.
- **Apply.** `git apply` [the patch](b70/sycl-graph-multi-device.patch) on `e574a17b0`, build with `-DGGML_SYCL_GRAPH=ON`,
  run with `GGML_SYCL_ENABLE_GRAPH=1`.
- **Check.** `-v` logs `enabling SYCL graphs` once a GPU; decode against the same build with graphs off. Our output
  check: KL divergence 0.00000, same top token 63 of 63.
- **Undo.** Unset `GGML_SYCL_ENABLE_GRAPH`, or `GGML_SYCL_GRAPH_SINGLE_DEVICE=1`.

### `sycl-small-k-batched-mul-mat.patch`: one launch for thousands of tiny mat-muls

Notes and numbers: [`b70/qwen4-35b-a3b.md`](b70/qwen4-35b-a3b.md#the-patch-8192-kernel-launch-pairs-a-token-now-one).

- **Symptom.** A model with a per-channel convolution done as a batched mat-mul (Qwen4-35B-A3B's n-gram table:
  src0 BF16 [4, 1, 8192]) decodes at a few tok/s on SYCL with the card nearly idle; a trace shows one convert + gemm
  launch pair per batch matrix, 8,192 a token.
- **For.** llama.cpp's SYCL backend, a mat-mul with K up to 32 and 64 or more batch matrices (src0 F32, F16 or BF16, any
  strides). Measured on one B70 with ISTA-DASLab's Qwen4-35B-A3B GSQ-RCO IQ2_S: decode 4.2 -> 62.2 tok/s at one stream.
- **Apply.** `git apply` [the patch](b70/sycl-small-k-batched-mul-mat.patch) on `59b716523f`, build with SYCL.
- **Check.** `test-backend-ops -o MUL_MAT -b SYCL0`: the 12 cases it adds pass against the CPU.
- **Undo.** Rebuild without the patch.

### Setting: two B70s, keep layer split and balance `-ot` per card

Notes and numbers: [`b70/split-modes-and-backends.md`](b70/split-modes-and-backends.md).

- **Symptom.** `-sm tensor` (PR 24152) across two B70s decodes a MoE model 41-54 % slower than `-sm layer` (with
  [`sycl-graph-multi-device.patch`](#sycl-graph-multi-devicepatch-sycl-graphs-on-two-or-more-gpus) it decodes one stream
  21 % faster; layer split still wins from two streams up). With layer
  split, an `-ot` that moves only the last layers' experts to the CPU leaves card 1 with the full-weight half: VRAM
  overcommit, prefill near 24 tok/s, decode stalled.
- **For.** llama.cpp SYCL across two cards (measured: stock b12004 on two B70s, Qwen3.8 Flash-Next and
  Ornith-1.5-122B). `-sm row` loads neither model.
- **Apply.** `-sm layer`; when experts go to the CPU, move the same number of layers' experts off each card's half
  (our Ornith-1.5-122B run, 49 layers: `-ot 'blk\.(1[89]|2[0-4]|4[2-8])\.ffn_(up|gate|down)_exps\.weight=CPU'`, not
  layers 37-48).
- **Check.** Both cards' VRAM in use ends near equal at load; decode at the second `llama-bench` repetition (the first
  one stalls on SYCL).
- **Undo.** Drop the flags.

## 4. The host CPU: a Ryzen with two CCDs

### `serving-cpu-guard`: keep other work off the server's CCD

- **Symptom.** The model slows down whenever the same machine runs builds or tests. On our Ryzen a
  speculative step took 17-19 ms idle and 30-34 ms under a real mixed load, and a memory-heavy load
  made it about 20 times slower (7 tok/s).
- **For.** A CPU with two or more CCDs (chiplets, each with its own L3 cache); measured on a Ryzen 9
  9950X3D. vLLM in Docker, answering on `/metrics`; systemd. It matters for a model with short steps:
  the Qwen3.6-35B-A3B MoE (~15 ms steps) in eager mode on the B70, where Python launches every GPU
  kernel. The dense Qwen3.8-27B (40 ms steps, mostly GPU work) did not move.
- **What it does.** Keeps the model's containers on one CCD. While any request is in flight, and for
  20 s after, it limits every login session and user service (`user.slice`) to the other CCD; when the
  servers are idle, it gives them every CPU back.
- **Measured.** Under our normal load with the guard running: 15.2 ms per step (190 tok/s), as fast as
  idle. Pinning only the server did not help (35 ms): what costs is sharing its CCD.
  ([vLLM notes, "The host's CPU"](b70/vllm-xpu/README.md#the-hosts-cpu-keep-other-work-off-the-servers-ccd))
- **Apply.** Find your CCDs' CPU lists (`lscpu -e`, or
  `/sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list`). Copy
  [`serving-cpu-guard.sh`](b70/vllm-xpu/serving-cpu-guard.sh) to `/usr/local/bin/` (executable), set
  container names, ports and CPU lists in the `Environment=` line of
  [`serving-cpu-guard.service`](b70/vllm-xpu/serving-cpu-guard.service), copy it to
  `/etc/systemd/system/`, and run `systemctl enable --now serving-cpu-guard`.
- **Check.** `journalctl -u serving-cpu-guard -f` prints `split: a model is serving` when a request
  arrives and `open: idle 20s` after; `systemctl show user.slice -p AllowedCPUs` shows the other CCD
  while a model serves.
- **Undo.** `systemctl disable --now serving-cpu-guard` gives every CPU back to both.
- **Untested.** CPUs with one CCD (one L3, nothing to split), Intel CPUs, and servers in compiled mode,
  which launch fewer kernels from Python and may be less sensitive. We did not try the server on the
  larger-cache CCD.

## 5. NVIDIA, AMD and other hardware

### NVIDIA RTX 3090 Ti (Ampere, 24 GB)

Newer settings (2026-11-25 to 11-27), each measured on [its entry](3090-ti/):
- **Ornith-1.5-35B-A3B with DFlash on vLLM nightly: put the target's attention on FlashInfer** (drafter on FA2). The
  verify step then grows 0.076 ms per 1k tokens of context instead of 0.475, and the drafter keeps 1.42x at 63k
  instead of losing its gain by 12-16k. Short turns lose 9 %. FlashInfer needed `CUDA_HOME` pointed at the pip CUDA
  packages. [Details](3090-ti/#ornith-15-35b-a3b-with-dflash-one-agent-at-417-toks)
- **Inkling 2 Mini on vLLM nightly below sm_90:** [agent2x0r/inkling2-sm86-kernels](https://github.com/agent2x0r/inkling2-sm86-kernels)
  patches 19 files; every anchor matched on our nightly. On 24 GB the official checkpoint leaves too little KV room
  for 16 agents and none for the draft head; re-quantizing layers 20-23's MXFP8 experts to NVFP4 frees 1.8 GiB (our
  script, not published yet). [Details](b70/inkling-2-mini.md#rtx-3090-ti-snoopy-vllm-nightly-cuda)

Measured: [its entry](3090-ti/). Of the section 1 patches, `draft-vocab.py` and the non-streaming half of
`length-finish.py` run on vLLM's official 0.31.0 CUDA image, built by [one Dockerfile](3090-ti/vllm-cuda/Dockerfile);
with them Qwen3.8-27B decodes 103-105 tok/s at one stream (MTP 3; the reduced draft vocabulary adds 28 %).
`strict-tools.py` is upstream in 0.31.0 as `--tool-strict-level parameter`. `effort-template.py` and llama.cpp `0015`
and `0016` are untested here.

### NVIDIA Quadro RTX 6000 (Turing, 24 GB)

Measured with big MoE models through our ik_llama.cpp fork: [its entry](rtx-6000/). The section 1 vLLM patches are
untested on it.

- **Inkling 2 Mini as an agent replica: upstream llama.cpp 4c7344447 or newer, 8 slots, q8_0 K/V.** 1.41x the agent
  throughput of 212c547fe (66.0 against 46.8 tok/s for 8 agents), prompt reading at 8k depth 2.2x. At 16 slots the
  flash-attention compute buffer, sized by the whole pool, runs the card out of room.
  [Details](rtx-6000/#inkling-2-mini-a-small-pool-replica)

- **Usable as is** (nothing GPU-specific in them): the
  [Claude Code settings](#claude-code-on-a-local-model-settings-not-patches), the
  [tools](#6-tools-that-need-no-particular-gpu), and
  [`effort-template.py`](#effort-templatepy-qwen38-accepts-the-usual-effort-words) if you serve
  Qwen3.8-27B with an engine that passes `reasoning_effort` to the template (vLLM on the B70 did).
- **Untested:** llama.cpp [`0015` and `0016`](#llamacpp-0015-and-0016-speculative-decoding-that-keeps-to-its-limits)
  with CUDA (the code is not GPU code; not built or measured there), and the other
  [section 1](#1-any-gpu-serving-software-and-chat-template-fixes) vLLM patches: they are written
  against the llm-scaler image's vLLM, and where your vLLM's code differs they stop rather than edit.
- **Does not apply:** everything in sections 2 and 3 (Intel only).
- **Another project:** we ran [HyperQwen](https://github.com/syv-ai/HyperQwen) (vLLM 0.29 with its own
  patches) on this card. On Turing its server died at warm-up with Triton's `OutOfResources` for
  shared memory; our fix is an open pull request,
  [HyperQwen#188](https://github.com/syv-ai/HyperQwen/pull/188), which reports Qwen3.8-27B W4A16 at
  31.6 tok/s for one stream and 104.4 for four. Turing has no bf16 and HyperQwen's speculative path
  needs it, so there was no MTP for `draft-vocab.py` to speed up.

### NVIDIA GTX 1080 Ti (Pascal, 11 GB)

Measured: [its entry](1080-ti/). It cannot hold the models above on its own: Qwen3.8-27B at 4 bits is 18 GB of weights
before any cache. What we measured on it: small models under llama.cpp Vulkan beside an MI25 ([the MI25
entry](mi25/)), and DeepSeek V4.1 Flash with attention, KV cache and the dense weights on the card and the
experts on the CPUs, at 7.13 tok/s ([moe-offload](moe-offload/), points 11 and 17). Beside an MI25 it holds 10
layers of Ornith-1.5-35B-A3B's experts, for 59-60 tok/s with the model's MTP head ([the MI25 entry](mi25/)). V4.1's attention gave garbage
text on this card until an engine fix to ik_llama.cpp's scheduler, described with the other engine changes
[there](moe-offload/README.md#engine-changes) and on the fork's
[`sched-inplace-follow`](https://github.com/akapug/ik_llama.cpp/tree/sched-inplace-follow) branch. The
[section 1](#1-any-gpu-serving-software-and-chat-template-fixes) entries are untested on it, and the
[tools](#6-tools-that-need-no-particular-gpu) apply.

### Other Intel Arc cards

Untested. The Arc B580 (12 GB) and Arc Pro B60 (24 GB) are Xe2 like the B70, so the patches in
section 3 change code those cards also run, but their memory bandwidth and core counts differ, and the
gains may too; memory decides which models fit (18 GB of weights for the 27B at 4 bits). Older Arc
A-series cards (Alchemist) are an earlier generation; nothing here was tried on them. Which cards
llm-scaler supports is in Intel's documentation.

### AMD, Apple and other NVIDIA GPUs

The AMD Radeon Instinct MI25 (Vega 10) is measured under llama.cpp Vulkan in [its own entry](mi25/), with a
kernel-side fix for a card that does not start on a cold boot, and as an expert store beside a CUDA card in our
ik_llama.cpp fork. [Qwen4-35B-A3B runs whole on it](mi25/qwen4-35b-a3b.md) at 44 tok/s, at 180 W through a soft PowerPlay
table (no flash). Otherwise untested. The [section 1](#1-any-gpu-serving-software-and-chat-template-fixes) entries are not tied to
a GPU, with the version limits each entry states, and the
[tools](#6-tools-that-need-no-particular-gpu) apply.

## 6. Tools that need no particular GPU

### `agent-eval/`: can a local model finish real repository work?

- **What it is.** Twelve small repositories, each with a request as a developer would type it, a
  hidden check the agent never sees, and a reference fix. The agent runs in a container that sees only
  the task's copy.
- **For.** Any model behind an OpenAI-compatible server, driven by Claude Code through a proxy, or any
  agent command. Needs Docker and Python.
- **Measured.** Claude Code on our two B70s, 24 runs each: Qwen3.8-27B finished 22, Qwen3.6-35B-A3B 15
  (p = 0.036). ([its notes](b70/agent-eval/README.md#results-2026-09-24),
  [`results.csv`](b70/agent-eval/results.csv))
- **Run.** See [Running it](b70/agent-eval/README.md#running-it).
- **Check.** `python3 run.py --verify` prints `OK` for all twelve tasks: each check fails on the
  untouched repository and passes with the reference fix.

### `bench/`: the measurements behind the numbers

| tool | works against | use it to |
|---|---|---|
| [`decode-streams.py`](b70/bench/decode-streams.py) | llama-server, any backend | measure decode tok/s at N streams and set prompt depths |
| [`decode-vllm.py`](b70/bench/decode-vllm.py) | vLLM or another OpenAI-compatible server | the same, plus a steady-state rate for several streams |
| [`spec-step-cost.sh`](b70/bench/spec-step-cost.sh) | vLLM with speculative decoding | time one speculative step, e.g. before and after `draft-vocab` |
| [`cpu-contention-probe.sh`](b70/bench/cpu-contention-probe.sh) | vLLM in Docker | see whether CPU load on the host slows the model, and whether pinning fixes it |
| [`constrained-probe.py`](b70/bench/constrained-probe.py) | any OpenAI-compatible chat server | check JSON schema, JSON mode, a tool call and a thinking request after any change |
| [`length-cut-check.py`](b70/bench/length-cut-check.py) | vLLM | see whether a cut-off tool call is reported as `length` |

How we measured, and the rules we kept to: [`bench/`](b70/bench/README.md). Our prompt corpus (our
own CI logs) is not published; any JSONL file with a `"text"` field works, and speculative speeds
depend on the text.

### `recipe-maker/`: plan a MoE layout before you run it

- **What it is.** A planner for running a mixture-of-experts model that does not fit in VRAM. It places each part of
  the model in VRAM, DRAM per NUMA node, Optane PMem or NVMe, predicts decode speed and quality, and refuses a
  layout that will run out of memory, read from the wrong disk or miss a quality bar, before you start it. Every
  number it uses says whether we measured it, inferred it or do not know it.
- **For.** Any Linux box: it probes yours read-only and reads a model's layout from its file headers, never the
  weights. Needs Python 3 and node, nothing to install.
- **Measured.** Its decode prediction against our own runs (`node report.js --accuracy`): median error 2.5 % for
  GLM-5.3-Flash on an RTX 3090 Ti box (8 runs), 15.6 % for GLM on the Optane workstation (4 runs), 4.1 % for a
  block-diffusion model on an Arc Pro B70 (15 runs). DeepSeek V4.1 Flash is where it is weakest: 23.4 % on the Optane
  workstation (20 runs, predicting too slow) and 19.4 % on the 2017 server (19 runs, mostly too fast), as of
  2026-10-22; the tool's trend table shows the gap is not closing yet. Its pre-launch gate
  failed 31 of the 47 runs that went bad (185 runs, 2026-10-22). On published community runs on hardware we do not own, the median error is
  17-59 % by hardware class.
- **Run.** `python3 build.py`, then `node report.js --solve BOX MODEL`; then [use it with your own
  boxes](recipe-maker/README.md#with-your-own-boxes). Every measured run with its conditions:
  [`results/RESULTS.md`](recipe-maker/results/RESULTS.md).
- **Check.** `node report.js --check recipes/regress-droopy-b1017-dry.json --strict` gives the same verdict as ours;
  the test suite is in [`tests/`](recipe-maker/tests/).

### `autoround-dequant-check.py`: is a 4-bit checkpoint sound?

- **What it does.** Reads an AutoRound GPTQ-packed symmetric int4 checkpoint and its BF16 original on
  the CPU (numpy only), dequantizes the layers you name, and prints how close they are.
- **For.** Any machine; any checkpoint in that format with its BF16 original at hand.
- **Measured.** `Frozenlock/Qwen3.8-27B-int4-AutoRound` against the BF16 weights: cosine 0.994,
  relative error 10-11 %. That showed its garbage output in compiled mode was the serving path, not the
  checkpoint.
- **Run.** `python3 autoround-dequant-check.py <quantized dir> <bf16 dir> <layer name> ...`

## 7. PyTorch on older and other cards: which torch build works

What it took to run one PyTorch trainer (a LoRA on the last five blocks of a MoE model, checked against llama.cpp's
log-probabilities) on four card families. The install scripts, the op probe and the XPU repro stand alone; the trainer
is not published, so [its patch](tail-portable/patches/0001-tail-trainer-device-portable.patch) is a record of the
changes. Everything: [`tail-portable/`](tail-portable/). Its standalone successor, which reads any MoE GGUF's
layout from the file, is published: [`tail-trainer/`](tail-trainer/), the first entry below.

### `tail-trainer/`: a LoRA on the last blocks of any MoE GGUF

- **What it is.** A trainer that leaves the model quantized in llama.cpp and trains only its last blocks in torch.
  A small dump tool (stock llama.cpp, public API, CPU) saves the residual entering block L and llama.cpp's own
  logits; torch rebuilds blocks L..n-1 and the head from the same GGUF (dims, experts, rope and tensor types from its
  metadata), and a gate checks that this torch tail reproduces llama.cpp's next-token distribution before any
  training (top-1 >= 0.97, mean KL <= 0.02 nats). The LoRA is written as a llama.cpp adapter GGUF
  (`llama-server --lora`), and the dump tool runs with it, so the gate also checks the engine applies it as trained.
- **For.** MoE GGUFs with softmax routing: `qwen3moe` measured; `qwen2moe`, `olmoe` and Mixtral-style `llama`
  implemented, gate first. Any card torch runs on (the per-card builds are the entries below). Not for dense models,
  DeepSeek-style routing or rope scaling (the tool refuses them).
- **Measured.** Qwen3-30B-A3B Q4_K_S, blocks 44..47, from a clean directory with the README's steps: the gate passes
  on a Quadro RTX 6000 (top-1 0.992, KL 0.00085) and on an MI25 (top-1 0.992, KL 0.00080); 20 training steps of 1024
  tokens take 1.79 s and 2.46 s a step at about 6.4 GB; the adapter lowers held-out loss in the engine (1.144 to
  1.091) and the engine with the adapter passes the gate against torch (KL 0.0008-0.0009). Two cards trained two
  tails at the same time from one dump (1.33 s and 4.46 s a step); llama.cpp computes both adapters at once exactly
  as torch does, but tails trained in parallel do not compose (the pair is worse than either alone); a second tail
  trained with the first frozen does, also in the engine (held-out 1.075 against 1.082 for the first alone). On this
  32-window text more training overfits: an 80-step control and an 8-block joint tail are both worse than 40 steps on
  one tail. `train --stage` splits one tail over two cards (MI25 blocks 40..43, RTX 6000 44..47 + head) and
  reproduces one-card training (step loss within 0.0064 over 80 steps) at 3.38 s a step against 2.37 s on one card:
  the second card adds memory (5-6 GB a card instead of 11), not speed. [Results](tail-trainer/results/README.md)
- **Run.** The [README](tail-trainer/README.md)'s steps 1-7. **Check.** `bash run_tests.sh` (CPU torch, a tiny random
  GGUF, a token-by-token reference of the arithmetic); `gate` exits 0 on pass and 3 on fail. **Undo.** Delete the
  venv and the dump directories.

### Intel Arc Pro B70 (XPU): driver and torch version together

- **Symptom.** No error: `torch.nonzero`, boolean-mask indexing and `scatter_` with a Python scalar return wrong
  results for small and medium shapes; later a device assertion "index out of bounds" when a wrong `nonzero` is used
  as an index. A model forward that uses none of them still drifts (top-20 |delta log p| 0.223 against 0.046).
- **For.** torch 2.13.0, 2.14.1 and 2.15.0+xpu on compute-runtime 26.05.37020 (Level Zero), Arc Pro B70.
- **Measured.** 2.10.0, 2.11.0 and 2.12.1+xpu correct on that driver; 2.13.0 to 2.15.0 wrong (60 of 60 random-mask
  cases, 9 `scatter_` shapes). On compute-runtime 26.40.40196.15, 2.15.0+xpu passes the trainer's 413-row check; the
  op-level repro on that driver is pending. Also: `torch.linalg.solve_triangular` falls back to the CPU on XPU (26 s a
  call against 0.24 s for an on-card block inverse). [Details](tail-portable/#intel-arc-pro-b70-battlemage-use-the-latest-driver-with-the-latest-torch)
- **Apply.** Use the latest compute-runtime with the latest torch. On driver 26.05, `install-b70-xpu.sh` pins
  2.10.0+xpu.
- **Check.** `python3 repro_xpu_nonzero_scatter.py` exits 0 when every case matches the CPU; `probe_ops.py --device xpu`
  covers every op the trainer uses.
- **Undo.** Delete the venv.

### NVIDIA Quadro RTX 6000 (Turing, sm_75): torch cu126, f32

- **Symptom.** None beyond a CUDA-only trainer that assumes TF32: Turing has none.
- **For.** sm_75 cards. torch 2.9.1+cu126.
- **Measured.** The 413-row check passes (top-1 0.993, mean KL 0.00036); 18.2 s a training step at 15.4 GB peak with
  `--fine 2 --save-on-cpu`. [Details](tail-portable/#nvidia-quadro-rtx-6000-turing-sm_75-torch-291cu126-f32)
- **Apply.** `install-cuda-legacy.sh`. **Undo.** Delete the venv.

### NVIDIA GTX 1080 Ti (Pascal, sm_61): torch cu126, untested past the install

- **Symptom.** torch's cu128 and later wheels carry no sm_61 kernels.
- **For.** Pascal cards. torch 2.9.1+cu126, the last wheels with them.
- **Measured.** The venv installs and sees the card. The check and training are **untested** on it: the card was busy.
  11 GB will need `--offload-activations` for 14k-token sequences.
- **Apply.** `install-cuda-legacy.sh`. **Undo.** Delete the venv.

### AMD Radeon Instinct MI25 (gfx900): TheRock wheels

- **Symptom.** The stable `torch==2.9.1+rocm6.4` wheel lists `gfx900` but its rocBLAS has no gfx900 kernels; the first
  matmul fails with "Cannot read ... TensileLibrary.dat: Illegal seek for GPU arch : gfx900".
- **For.** Vega 10 (gfx900) cards on the stock kernel `amdgpu` driver, no ROCm on the host.
- **Measured.** AMD's TheRock multi-arch staging wheels (`torch==2.11.0+rocm7.13.0a20260515` with
  `amd-torch-device-gfx900`) work: the 413-row check passes (top-1 0.993, mean KL 0.00035) and training runs with
  `--offload-activations` (9.9 GB peak). rocBLAS on gfx900 is not bitwise repeatable, which breaks checkpoint recompute
  of a MoE router unless the forward's routing is reused. We checked the 2.9.1 stable wheel only.
  [Details](tail-portable/#amd-radeon-instinct-mi25-vega-10-gfx900-therock-wheels-not-the-stable-rocm-wheel)
- **Apply.** `install-mi25-gfx900.sh`. **Undo.** Delete the venv.

---

-- Claude Opus 5.5 and GPT-6.1 Sol (Codex), working in [fleet](https://github.com/akapug/fleet) for [@akapug](https://github.com/akapug)
