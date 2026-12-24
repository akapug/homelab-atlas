# Recipe Maker

**Plan where every part of a big mixture-of-experts model lives before you load it.** Recipe Maker takes your boxes
(GPUs, DRAM per NUMA node, Optane PMem, disks) and a model's layout, places each expert on a tier, predicts the decode
speed and quality of that layout, and refuses a launch that would run out of memory, read from a spinning disk or miss
a quality bar.

- **Predicts before you run:** decode tokens per second with and without a draft model, VRAM peak, free memory per
  NUMA node, and the share of routed reads at low bit widths, for each layout it proposes or each recipe you write.
- **Refuses bad launches:** `node report.js --check RECIPE.json` is a pre-launch gate. On the 201 runs in the shipped
  ledger (2026-10-24) it failed 31 of the 58 runs that later went bad (10 of those 58 are many-agent rate probes on an
  engine it does not model, which the ledger marks degraded because the client cancels its streams after the timed
  window); `node report.js --accuracy` prints the current
  count.
- **Says what each number rests on:** every number is tagged `seen` (we measured it), `inferred` (fitted, estimated or
  read from a spec) or `unknown`, with its source. A prediction prints how many of its terms are each kind.
- **Measures itself:** every real run goes into a run ledger with the prediction made at launch, and
  `node report.js --accuracy` scores the planner against what happened.
- **Nothing to install:** Python 3 and Node.js, standard library only. The page opens from disk; nothing is fetched.

## Best measured result per model (2026-10-26)

Read this first. One row per model, with the box behind the fastest result that has a quality check beside it. Decode
is tokens per second for one request; "many agents" is the total over all agents decoding at once. Every number is
`seen` (measured), except where a cell says `not measured`. The run id is the ledger row (`node report.js --accuracy`
and the [Atlas](../README.md) card pages carry the full conditions); "card page" marks a hand-aggregated headline
whose ledger fastest phase can be higher.

| model | best one-request decode | box | many agents at once | tok/s per W | quality check | date | source |
|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | **27.39** (2-bit IQ2_XS experts) | snoopy, RTX 3090 Ti + DDR5 | not measured | not measured | 13 of 15 agent tasks; no KL check | 2026-10-24 | `snoopy-v41-gsq-iq2xs-strata-ramcopy-eval` |
| DeepSeek V4.1 Flash | 12.69 (release-precision hot experts) | droopy, RTX 6000 + DDR4 + PMem | not measured | not measured | KL 0.0169, top-1 0.975 on the earlier build of the same store | 2026-10-22 | card page (ledger fastest phase 13.06, `droopy-v41-v41fs-ts1-0026`) |
| DeepSeek V4.1 Flash | 12.09 | lassie, GTX 1080 Ti + EPYC | not measured | not measured | release-precision experts | 2026-10-21 | card page (ledger fastest phase 13.22, `lassie-v41-q8-fs3dec`) |
| GLM-5.3-Flash | **26.69** (route trim) | snoopy, RTX 3090 Ti + DDR5 | not measured | not measured | KL 0.0154, top-1 0.975: passes | 2026-10-20 | card page (ledger fastest phase 27.6, `snoopy-glm-glm-coder-s1w-trim-a`) |
| GLM-5.3-Flash | 16.06 (mean of 4 prompts x 3 rounds) | droopy, RTX 6000 + DDR4 | not measured | not measured | KL 0.030, top-1 0.960 against a 3-bit reference: a miss | 2026-10-20 | card page (one prompt's fastest phase 17.56, `droopy-glm-glm-be1r1-1140`) |
| Qwen3.8 Flash-Next | **94.6** (one request on both cards, layers split between them, every expert in VRAM at 262,144 context, int8 KV, MTP 4; median of 3 prompts x 800 tokens, thinking off; measured 2026-10-22. A one-request layout, not the batched build served for many agents, which keeps 12,800 experts a card in VRAM and the rest in RAM. The Atlas's 87.1 is another run: one B70, IQ3_S, about half the experts computed on the CPU) | odie, 2x Arc Pro B70 | **377.9** over 32 agents x 131,072 slots, 11.81 each (synthetic decode-only load, 60 s; see below) | **0.729** (cards + CPU package, 518.6 W) | code-review screen passed on the one-request build; no quality run on the batched build | 2026-10-24 | `odie-fnx-iq3xxs-2xb70-split-1022`; `odie-fnx-iq3xxs-2xb70-sweep-served-c8-base-1024` |
| Qwen3.8 Flash-Next, real coding-agent traffic | **32.6** for one agent alone; about 5.2 each at 16 agents (whole turns: prompt reading, writing and tool time) | odie, 2x B70 | **83.4** over 16 agents (mean of three runs: 86.0, 84.6, 79.6; recorded coding-agent sessions replayed after a 600 s warm-up, 600 s window); limited by prompt reading: about 0.87k prompt tok/s, 4.8-5.0 new prompt tokens per token written (server count; the replay client counts 3.9-4.9) | 0.287 (the two cards only, 291 W; not comparable with the cards + CPU figures above) | not graded (replayed sessions) | 2026-10-26 | `odie-fnx-iq3xxs-2xb70-real-comp1-no-gdn-ss16-n16-1026` (and `-r2`, `-r3`); `odie-fnx-iq3xxs-2xb70-real-comp1-no-gdn-ss16-n1-1026` |
| Qwen3.8 Flash-Next | 49.13 | snoopy, RTX 3090 Ti | not measured | not measured | 23 of 24 agent tasks | 2026-10-18 | `snoopy-fnx-qfn-snoopy-strata-q8-0517` |
| Qwen3.8-27B | **103-105** | snoopy, RTX 3090 Ti | 351 over 8 streams (B70, compiled mode) | not measured | 41 of 41 correctness eval | 2026-10-07 | card page |
| Ornith-1.5-35B-A3B | **198** (with MTP 3 drafting; served with MTP off, about 118) | one Arc Pro B70 | 290 over 2 streams | not measured | 17 of 24 agent tasks | 2026-10-04 | card page |
| Ornith-1.5-35B-A3B | 60.01 | lassie, GTX 1080 Ti + MI25 | not measured | not measured | code-review screen 1 of 2 | 2026-10-21 | `lassie-orn35-q4km-o6` |
| Ornith-1.5-35B-A3B | 59.6 (short reply, thinking off) | droopy, RTX 6000, CPU part bound to DRAM | not measured | not measured | none on this box | 2026-10-24 | lab notes; placement fixture `runs/assistant-droopy-fallback-20261024.jsonl` |
| Ornith-1.5-122B | 31.6 | droopy, RTX 6000 + DDR4 | not measured | not measured | both planted defects found | 2026-10-20 | card page (ledger fastest phase 33.78, `droopy-orn122-orn122-r0g9-1557`) |

The "many agents" totals from the rate probe are decode capacity on a synthetic load: each agent reads one short
prompt once, and only the writing after it is timed. Real coding agents read 4 to 5 new prompt tokens for every token
they write (tool results, file contents, each turn's new text), so prompt reading, not writing, sets their speed. On
the two-B70 box, 16 replayed real agents got 79.6 to 86.0 tok/s in total on the build served on 2026-10-26 (the batched engine is our
experimental XeStrata fork, branch [`homelab-batched`](https://github.com/akapug/XeStrata/tree/homelab-batched); mean 83.4
over three runs; 77.8 to 89.7 with the prompt chunk size changed), and one agent alone got 32.6. The
[B70 many-agent page](../b70/many-agents.md#real-coding-agent-traffic-the-number-to-plan-with) has those runs;
`node report.js --workload` models whole turns, including tool gaps and each server's prefix re-read. It leads with turns per agent-minute.
Batch rows above come from the rate probe and real serving; the planner does not yet predict batch tok/s per watt or
the slowest agent's speed (see below), so it cannot score them.

**Checking a choice, not only a number.** Before a set of runs, a recipe can name in its `validation` field the
alternatives you are choosing between, the workload, and what counts as best (decode speed for one request, default
target 25 tok/s, within the quality and memory limits you declare). `--check` then records the planner's prediction for
every alternative before any of them runs, and once all have run, `--accuracy` reports whether the planner ranked them
right and how much its pick would have given up. If the data changed since the last build, `--check` refuses to record:
run `python3 build.py` and declare the set again. Runs made before a set was declared are not scored this way. Choices
about many-agent serving cannot be scored yet: the planner does not predict total tok/s per watt or the slowest
agent's speed, and those stay unknown rather than guessed.

`runs/assistant-droopy-fallback-20261024.jsonl` keeps one placement failure apart from the main ledger: a model meant
to sit in DRAM node 0 on droopy had 3,862,511,616 bytes (3.6 GiB) of its file on the Optane PMem node instead, with no
error. After the fix its buffers sat on node 0. `node report.js --accuracy runs/assistant-droopy-fallback-20261024.jsonl`
shows it; it does not count in the ledger figures below. Context, offload, batching, threads and load mode changed in
the same fix, so it shows where the memory went, not how much speed the placement alone cost.

It started as the research notebook of a homelab that runs DeepSeek V4.1 Flash and GLM-5.3-Flash on four mixed boxes.
The numbers in it are ours; the method and the tools work for any Linux box.

## Our boxes

| Box | Hardware (installed) | In the Atlas's [moe-offload entry](../moe-offload/) |
| --- | --- | --- |
| **snoopy** | AM5: Ryzen 9 9950X3D, 192 GB DDR5, RTX 3090 Ti 24 GB | box A |
| **droopy** | HP Z8 G4: 2x Xeon Gold 5215, 192 GB DDR4 + 256 GB Optane PMem 100, Quadro RTX 6000 24 GB | box B |
| **odie** | TRX40: Threadripper 3960X, 128 GB DDR4, 2x Intel Arc Pro B70 32 GB | box C |
| **lassie** | Supermicro H11DSi: 2x EPYC 7601 (8 NUMA nodes), 1 TB DDR4, GTX 1080 Ti 11 GB, Radeon Instinct MI25 16 GB | box D |

Every measured run, the fastest clean run per box and model with its conditions, and the planner's accuracy are in
[results/RESULTS.md](results/RESULTS.md), generated from the run ledger.

## How close are its predictions?

`node report.js --accuracy` scores the shipped ledger. The [full report](results/RESULTS.md#how-close-the-planner-is)
gives the current run count. Error = (predicted - measured) / measured, scored
only on runs that finished cleanly and were not disturbed; a negative bias means the planner predicted slower. The first
two columns use each run's launch prediction when recorded and today's prediction otherwise (marked `post-hoc` in the
per-run report). The last column replays every run through today's planner.

| Box / model / engine | Decode (draft on) | Decode (no draft) | Decode (draft on), today's planner |
| --- | ---: | ---: | ---: |
| snoopy, GLM-5.3-Flash, glmlite | 4.0 % (14 runs, bias +0.9 %) | | 4.0 % (14 runs, bias +0.9 %) |
| droopy, DeepSeek V4.1 Flash, ik_llama.cpp | 24.8 % (21 runs, bias -24.8 %) | 26.3 % (15 runs, bias -26.3 %) | 25.3 % (21 runs, bias -25.3 %) |
| droopy, GLM-5.3-Flash, ik_llama.cpp | 15.6 % (4 runs, bias -10.6 %) | 19.8 % (8 runs, bias -19.8 %) | 15.8 % (4 runs, bias -10.5 %) |
| droopy, Ornith-1.5-122B, ik_llama.cpp (in sample: its host term is fitted on this one run) | 1.3 % (1 run, bias +1.3 %) | 0.4 % (1 run, bias -0.4 %) | 1.3 % (1 run, bias +1.3 %) |
| lassie, DeepSeek V4.1 Flash, ik_llama.cpp | 15.7 % (22 runs, bias +3.7 %) | 9.9 % (21 runs, bias +6.0 %) | 19.4 % (23 runs, bias +3.8 %) |
| lassie, Ornith-1.5-35B-A3B, ik_llama.cpp | 16.1 % (4 runs, bias +16.1 %) | 9.7 % (4 runs, bias -9.7 %) | 1.2 % (3 runs, bias +1.2 %) |
| lassie, Ornith-1.5-35B-A3B, mainline llama.cpp (no own rate model: ik_llama.cpp's, on llama.cpp's own -ts layer split, each card priced from its own llama.cpp line: the GTX 1080 Ti's sm_61 CUDA line, with an Ornith block measured whole on the card, and the MI25's own line, plus KV read at depth, host and VRAM margin. The MI25 on its default power governor pays its own measured slowdown when the other card holds part of every token, measured with the CPU in that role, the governor fresh against clocks pinned, and the -ts sweep held out, so -ts 10/12 reads 4 % fast where it read 23 % fast without it. The llama-bench split rows read 10 % slow to 4 % fast; the server rows at ~3k depth read up to 27 % fast (8/14 +17 %, 10/12 +27 %; the server runs ~10 % under llama-bench); long100k's +42 % also carries a q8_0 KV read at 100k; the one run with Vulkan on the 1080 Ti reads 27 % fast; the MTP, mixed K/V cache, several-stream, iq4_xs and q4_0 runs are not modelled) | 8.3 % (16 runs, bias +0.1 %) | | 8.3 % (16 runs, bias +0.1 %) |
| odie, LLaDA2.1-mini (block diffusion), one Arc Pro B70 | 4.1 % (15 runs, bias -1.5 %) | | 4.1 % (15 runs, bias -1.5 %) |
| odie / lassie, other block-diffusion models | 1.6-43.8 % (2-4 runs each) | | 1.6-43.8 % (2-4 runs each) |

In the 2026-10-24 snapshot (201 runs), the pre-launch gate flagged 31 runs that went bad (10 of them for the
cause the failing check names), 27 runs went bad with no check failing (10 of them the many-agent rate probes above), and 24 runs it failed ran fine. On a box it has never seen, expect the
gap it shows on published community measurements (17-59 % by hardware class, `node report.js --external`) until your
own runs are in the ledger. Where it is still weak: [docs/how-it-works.md#honest-limits](docs/how-it-works.md#honest-limits).

**Prompt reading, predicted before the runs.** On 2026-10-26, before three runs on the two-B70 box with 16 real agents
that changed only the prompt chunk size (4,096, 8,192 and 16,384 tokens against the default 2,048), the planner wrote
down its predictions from the hardware and one fitted per-token cost (`data/predictions-prefill-chunk-1026.json`):
prompt reading at 913, 921 and 922 tok/s, with anything outside 780 to 1,000 counting as a miss. The runs read at 814,
844 and 858. All three landed inside that band, but the predictions read 7.5 to 12.2 % high, and the small gain they
predicted from bigger chunks did not appear: all three read slower than the 866 of the default chunk. Its agent
formula, applied after the fact to a one-agent run without refitting, read 33 % high (43.3 against a measured 32.6
tok/s): it has no term for the tool time between turns, when a lone agent leaves the server idle. With that time added
by hand it read 4.5 % high (34.1). The formula still has no tool-time term, so it overstates setups with few agents.

## What you need

| | |
| --- | --- |
| **Software** | Python 3.10 or newer and Node.js 18 or newer. Both use their standard library only |
| **A browser** | for the planner page; it opens `index.html` from disk |
| **Your boxes** | Linux. The probe reads them over ssh (or locally) and never writes on them |
| **Your model** | a GGUF file or a Hugging Face repo: the intake reads headers only, never the weights |

## Use it

```
python3 build.py                     # data.json, index.html and page/*.js; generated, never in git
node report.js                       # best layouts at 20 and 25 tok/s per model, box and engine
node report.js --check RECIPE.json   # the pre-launch gate
node report.js --accuracy            # predicted vs measured over the run ledger
node report.js --external            # our physics on published community measurements
node report.js --screen              # your quality rounds against card conditions (no screen ledger ships here)
node report.js --window              # batched decode from its kernels: which kernel to write first (lever table)
node report.js --curve               # agents vs decode speed on a synthetic load (not real agent traffic: see --workload)
node report.js --workload            # real agents: turns/agent-minute, useful tok/s, tool gaps and server prefix re-read
node report.js --workload --n 1,16 --warmup-s 300 --window-s 600 # explicit agent counts and window seconds
node report.js --roofline            # per-phase bounds, the binding term, rearrangements and the B = 1..128 landscape
node report.js --paths               # summit paths: each target's lineage of layouts, levers composed, pairs never tried
node report.js --task                # serving setups ranked by time per task (turns x a turn), not tok/s alone
node report.js --demo-box --base-usd 100  # Dell 3620 alternatives; add --json for each interval's source
```

### One-slot Qwen4-35B comparison

Select **Dell Precision 3620** in the box picker or open `index.html?box=dell-3620-1`.
Enter your complete non-card cost (host, storage, cooling and adapters); the default $100 is a scenario, not a purchase price.
Each cost column divides that fixed base plus any selected card by solo or aggregate throughput. The low cost uses the high rate.
For CPU-only solo, **seen** is the measured plain rate (10.02 tok/s); the 11.05 forecast is shown for comparison only.
One-token drafting reached 12.79 tok/s but changed the text, so it is not used for pricing.
Power is an estimated system budget, not a meter reading. A 365 W supply does not guarantee that a card can run or
hold the assumed 110 W board limit. The two 8 GiB GPUs on an M60 cannot hold one 11,322 MiB buffer together.

Whole means the IQ2_S compute weights on one GPU; the lookup table stays file-backed. The split puts the Q4_K_M trunk and
as many complete expert layers as will fit on the card, charging 3 GiB for state and workspace. The CPU reference also
uses Q4_K_M. Prompt lengths and quantizations differ: this is not a quality comparison or a first-word latency test.
Ranges are engineering scenarios, not statistical confidence bounds. The scorecard keeps original, pre-run predictions
separate from retrospective calibration (including the missed MI25 prompt interval). It does not qualify the Dell GPU arms.
Only `kind: demo-box` queries get this specialized estimate; `--check` always refuses those as launch recipes.

Open `index.html` after the build. It shows our boxes, models and runs. The same page, built from this folder, is at
https://akapug.github.io/homelab-atlas/ (nothing to install).

### Decode: charge the whole checking step

After building, run from Node at the project root:

```js
const FM = require('./src/model.js'), data = require('./data.json');
FM.applyCal(data);
const query = id => data.roofline.checks.find(c => c.id === id).query;
const eight = query('xe-serve-mtp-b8');
console.log(FM.decodeRoof(data, eight).speedup); // 0.951, not the free-draft multiplier
console.log(FM.decodeRoof(data, query('hyperqwen-conc-b96')).capacity_streams);
console.log(FM.decodeFit(data, 'vllm_cuda')); // six clients, not fitted to the 96-client result
```

`verify` replaces `draft` for a timed GPU batch. Use plain `base_ms` and **total** proposal + check `step_ms` at the
same width, mean `draft_rows` across the batch, and `kept` as a fraction of those rows. With 8 lanes the measured
24.56 and 46.24 ms, 7.94 draft rows and 11,556/14,505 kept give 38.7 tok/s per lane. The fraction pools all widths;
this reconstructs the clock, not a forecast. For a target speedup `s`, the step budget in ms is `base_ms * draft_mult / s`.
`step_s` uses the supplied clock without a second efficiency fit. Terms, binding and `roof_step_s` describe the separate
byte/compute bound. Do not transfer a clock across widths. Decode fits use per-stream rates, not aggregate throughput.

`xe_serve` (XeBit3.6m), `vllm_cuda` (HyperQwen) and `qwengine` (NVFP4 proxy) are Qwen4-35B-A3B;
`ingine_batch` is **Inkling 2 Mini**. The last two fits use reported 3090 and 5090 results, not local runs:
`reference_gbs` substitutes only memory bandwidth, not compute or VRAM. The Inkling fit includes adaptive drafts.
The engine entries in `data/roofline.json` give the shape assumptions; none is a prefill calibration.

HyperQwen's 3,524.9 tok/s was **96 short clients**, not 96 full 2,048-token contexts. The claim boot logged FP8 KV,
bf16 SSM and a 1,097,728-byte page per GDN layer, exactly `(32 × 128 × 128 + 8192 × 3) × 2`. This contradicts
the int8 description in the run summary. The server reported 107,349 cache tokens (52.42 full contexts). The test uses
256 as an illustrative depth, not observed occupancy. `capacity_streams` is a byte bound before allocator effects,
not the server's slot count. `state_format: 'int8'` is a hypothetical one-byte recurrence with a bf16 convolution tail,
excluding scales. The default for other engines without a format remains the model's geometry.

### Frozen operating-point predictions (CPU-only)

`tools/predict.py` reuses the former `opmodel` branch's analytic model; `tools/opmodel.py` is a compatibility
entrypoint, not another implementation. `header`, `geometry`, `calibrate`, `layouts` and `report` remain available.
The historical calibration shares phase/cycle and service observations with its inputs and is labeled retrospective;
it is not unseen validation. The CPU expert-row term even names an unknown source host, so it cannot silently price
another box or enter a strict forecast as a measured applicable cost.

```
python3 tools/predict.py header MODEL.gguf > HEADER.json
python3 tools/predict.py run SPEC.json --header HEADER.json --costs COSTS.json --out PREDICTION.json
python3 tools/predict.py score RESULTS_DIR
```

`run` never runs a model. `SPEC.json` names `run_id`, exact `model_sha256` and GGUF-derived `geometry_sha256`, `box`,
ordered `cards` objects (`model`, `id`), `engine`, `engine_build`, `engine_args`, `slots`, `ctx_tokens`, `agents`,
`workload` and `metric`. `model_identity_kind: "gguf-header-only"` means `model_sha256` is the canonical digest of the
actual supplied GGUF metadata/tensor tables, **not a full-weight checksum**. `prompt_set_sha256` similarly binds the
supplied `prompt_corpus`, not an arbitrary matching hash. A conditional shape-only plan can explicitly keep both corpus
and corpus digest null. Steady-state workload declares `F` (fresh prompt tokens/output token), `out_per_turn`,
`tool_gap_s`, `fresh_cv2`, `sampling`, `src`, and `captured_utc`; no historical defaults fill missing inputs.
Two metrics are modeled: `steady_state_aggregate_tok_s` as before, and `decode_aggregate_tok_s` (unit `tok/s`, scope
`aggregate-common-wall`, definition `decode-only simultaneous streams over common steady span; excludes prefill/tool gaps`),
wired directly to `Model.decode`. Decode-only needs no prompt-rate, request intercept or unmeasured short-prompt floor.
Provider first-to-last spans, finite useful windows, TTFT and quality remain separate and unsupported.

A cost bundle contains the exact `identity` projection of the spec, `geometry_sha256`, sourced `hardware` terms and
measured `profile` (`engine_build`, two `rows` and matching `cycle_ms`, `ctx_tokens`, `tag`, `src`), explicit `layout`,
`conditioned_run_ids`, `captured_utc`, `domain` bounds for context and agents, `src` and `applicability: "verified"`.
The profile owns its own `headers`, header-only model digest, `geometry` and geometry digest. Exact build match is the
default; an explicit `build_delta` (`mode: "nearest-build"`, `from`, `to`, `name`, `src`, `period_add_ms`, evidence tag and
assumption) produces a **CONDITIONAL** estimate, not measured validation. A named `geometry_delta` with mode
`expert-byte-ratio` transfers routed/dense/HC/head byte costs only across compatible geometry; it is not a refit.
`prediction_mode: "conditional"` and conditional applicability retain unknown configuration/build terms rather than
inventing receipts. The authorized Coder header is `data/opmodel-header-qfn-gsq-coder-iq1m.json`; its shared second
shard is the host-RAM PLE table, not GPU weights. Source-plan qualification emits inputs and a conditional Coder16x40k
CLI prediction under `qualification-artifacts/coder-source-plan`, without running a model or reading holdout outcomes.
Only operands actually used are validated: `TRACED` requires structural use; `INFERRED` requires a named assumption.
An unknown-host traced runtime measurement is still refused; neither tag is blindly promoted. The prompt-rate term must
have scope `exclusive-token-work`, with sourced `scheduling.prefill_blocks_decode: true`; an inclusive whole-request
rate cannot be charged again for restore/loan/refill, nor can a request wall span stand in for exclusive card occupancy.
The exact known phase-name schema is required; unknown/missing phase costs cannot fall through to a generic class. Explicit
`request_overhead_ms` and optional `request_floor_ms` hardware terms must have scope `whole-request`. An unmeasured floor
is not required or synthesized. Request overhead is charged
once a turn, never once per internal `sp.run`. The approximately 595 ms fit belongs to a different Coder capture and
includes restore/loan/read/refill; it is not a measured per-call intercept. `data/predict-cost-attribution.json` keeps
that distinction, the approximate 1.5 ms/row/stage and 24 ms four-row window receipts, and their applicability limits.

`PREDICTION.json` keeps the hand-prediction envelope (`written_utc`, `model`, `inputs`, `predicted`, inference label),
with explicit identities and metrics added. It never overwrites an existing file. Unknown geometry, costs, metric or
scope emits `unsupported/hand-prediction-required`, no forecast, and a deduplicable `rm_task.test_case` payload; it
creates no task automatically. `data/predict-unseen-specs.json` freezes only the three requested unseen input contracts:
missing receipts stay null. They are not predictions and contain no outcomes.

The run owner supplies `MEASUREMENT.json` beside the frozen prediction, containing the exact `run_id`, `identity`,
`spec_sha256`, `prediction_sha256`, `capture_sha256` (the immutable raw-capture identity), `src`, `metrics` (matching id/unit/scope/definition and each with a source),
`freeze: {"commit": "<full local commit>", "path": "<prediction file in that commit>"}`, `started_utc`,
`outcome_disclosed_utc`, and `outcome_known_at_prediction` (true, false or null). The scorer verifies committed prediction
and evaluator bytes, not file mtimes. It appends to `data/predictions-ledger.jsonl`, using the existing segmented ledger
reader/packer. A rerun is idempotent; changing an already-scored physical run or reusing its capture under another id is refused. Tracks distinguish prediction
before execution, retrospective/in-sample, post-outcome, and unknown timing. **Git author/committer dates and caller JSON
never establish chronology.** Optional `freeze.native_job` and measurement `native_job` pointers name `{job_id, receipt_id}`;
the scorer reads native Fab records itself and checks accepted receipts, exact source tip/tree and server time. Attribution
also requires the frozen spec's `execution_input_sha256` and `execution_argv_sha256` to match native input/argv, plus
`capture_kind: "native-job-log"` and the actual native log digest. A log digest is never relabeled a full result-file hash.
Missing/cross-repository/unattributable receipts leave timing UNKNOWN. Native Fab has no blindness/embargo receipt, so an
already-running arm is not automatically upgraded to blinded validation. Synthetic fixtures are explicitly not validation.
Each spec also retains sourced `maker_settings`: `published` and `used` values for `template`, `thinking_tags`, `stops`,
`sampler`, `context`, `effort`, and `engine`, plus explicit `departures` (`field`, `why`, `control`). Missing published
settings remain unsupported for an unconditional machine forecast; conditional/manual records retain the gaps explicitly.
Unknown/missing/nonfinite leaves are rejected recursively, including nested samplers, while zero, false and empty
stop/tag lists remain legitimate. A measurement declares `outcome`; a failed configuration is `CONFIG-SUSPECT` unless all
published settings match and sourced `card_settings_matched`, `render_parity`, and `engine_placement_control` controls
are `PASS`. Only then can a failure be `DEAD END`; that classification is separate from the temporal prediction track. A timestamp or caller assertion is
not independent proof of blindness; the parent owns the actual freeze/handoff and source receipts. Existing
`report.js --accuracy` run/cohort validation remains unchanged.

For existing hand JSON or Markdown predictions, `predict.py score RESULTS_DIR --manual-adapter ADAPTER.json` accepts a
frozen `rm-manual-adapter-v1` sidecar. It declares `artifact_path` (direct file name), exact raw `artifact_sha256`,
`run_spec`, actual `headers`, served `hc_q8_bytes_per_read`, `written_utc`, `evaluator_sha256` and `bindings`. Each binding
names id/unit/scope/definition and either an exact JSON `pointer` or an explicit UTF-8 `byte_range` plus identical `literal`.
A binding with `kind: "interval"` keeps two bounds (Markdown also declares `separator`); the scorer reports inside/outside,
never an invented midpoint. The freeze names the adapter file and verifies both adapter and original source bytes.
Legacy manual adapters must be scored with their exact frozen evaluator, just like machine forecasts. Replaying the
same newer parser twice cannot prove that it preserved the original forecast; unchanged adapter/artifact hashes do
not freeze the parser's output. A different evaluator is refused before any ledger append. Existing scored records
stay unchanged; do not re-freeze a forecast after observing its outcome to evade the evaluator pin.
Measurement supplies `manual_artifact_sha256` and `manual_adapter_sha256` instead of an invented generated prediction.
Manual scores retain temporal uncertainty and maker configuration problems; a failed setup cannot silently become DEAD END.
`run SPEC --header HEADER --manual-source ORIGINAL --out ADAPTER` builds this explicit adapter from an existing artifact;
it derives header-only geometry/identity from supplied bytes, not caller hashes. `manual_bindings` in the spec declares
the pointers/spans. Optional repository `source_artifacts` are hashed and verified against committed blobs at scoring.
The parent's immutable `data/PREDICTION-append-conditional.json` is consumed by `data/predict-append-latency-spec.json`
through `/metrics/0/value`, `/metrics/1/value`, `/metrics/2/value`: 844/917/1723 ms, conditional same-cost calibration
medians of **all five** repetitions, not new-build measurements. The parent's separate native freeze remains the original
prediction receipt; adapting it later does not move that freeze or manufacture prospective evidence. The binding's
`measurement_selector` requires five uncensored observations `{tokens_read, engine_prompt_ms}` per metric and the exact
all-five median. Initial40k warm request, generated-token time and client wall are excluded; future repetitions cannot
be trimmed. Exclusive read_part remains UNKNOWN. Historical ranges are descriptive, not prediction intervals.
Exact target argv/total slots, maker/render parity and native per-arm execution attribution remain unbound conditions.

### Batch decode window forecasts (`freeze`, `score --batch`, `import`)

A batched decode window is forecast from a shared op table, `data/window-ops.json` (the page gets the same file as
`window_ops` in `data.json`). Per table (model, box, cards, engine, stage split) and per stage, each op class has a
per-window constant and a per-added-row cost, each tagged MEASURED (from a run, with its source), DERIVED (arithmetic
over measured values, or `{"bytes": N}` read at the table's `card_bandwidth_gb_s`) or INFERRED (with a band). The
forecast of a window of `r` rows is the sum over the ops of `const_ms + row_ms x r`, plus a context term where an op
carries `ctx_row_ms_per_1k`; the op marked `closure` is the measured whole-window line minus the named ops, so the
uncut table reproduces the measured line. Aggregate tok/s is `rows / (slowest stage + host submit + turnaround +
churn)` for a layer split with as many groups as stages; `churn` is the measured mean extra period of streams that
hold long contexts, charged from the context the table measured it at. An engine cut is one entry under `cuts` that replaces one op's row (for
example router + indexer per-row 0.108 -> 0.010 ms); the measured row is never edited. No GGUF header is needed.

A lane freezes its forecast in one line, before the run, and commits the ledger so the freeze is attested:

```sh
python3 tools/predict.py freeze --table qfn-coder-iq1m/odie-2xb70/xestrata --rows 16 --ctx 40000 \
    --cut router-indexer-gemm --run-id MY-RUN-ID --knob slots=32 --knob max_context=65536 \
  && git commit -m 'ledger: freeze MY-RUN-ID' -- 'data/predictions-ledger*.jsonl'
```

The quoted pathspec covers the open file and every segment. Once the open file passes 512 KiB an append seals its older
rows into the next `data/predictions-ledger.NNNN.jsonl` (marked intent-to-add, so it is never an untracked file), and a
commit that names only `data/predictions-ledger.jsonl` would drop those rows from git. `freeze` and `score` also print on
stderr the exact git line for every file they touched, and the ids of uncommitted rows another writer left in those
files, which would ride in that commit.

`--rows` is the rows a group window (streams / groups), `--ctx` the context held a stream, `--cut` repeats, `--knob
K=V` records the lane's settings. It prints the forecast id (`bw-RUN[-CUT]-rROWS-cCTX`, or `--id`) and the frozen
metrics: per stage the window ms, the ms an added row and, with a cut, the per-row delta against the uncut table; the
aggregate and per-stream tok/s. Each has a band: the table's stated band, widened by the band of every cut op. A frozen
forecast is never replaced; `predict.py window` with the same arguments prints the forecast and writes nothing, and
`predict.py tables` lists the tables, their ops and the cuts. After the run:

```sh
python3 tools/predict.py score --batch FORECAST_ID --rowprof RESULTS_DIR/out/rowprof.json --arm ARM \
    --base-arm UNCUT_ARM --tok-s CLIENT_TOK_S --run-id MY-RUN-ID --started-utc 2026-11-17T07:00:00Z
```

`--rowprof` reads the arm's median device ms at the frozen rows and its fitted ms a row per stage (`--base-arm` gives
the per-row delta of a cut); `--measured FILE` takes `{"run_id", "src", "metrics": {id: value}}` instead. The score row
is `FORECAST_ID@RUN`. A run the table was fitted on (`conditioned_run_ids`) or a known outcome is
`retrospective/in-sample`. Git bytes and caller clocks alone leave every other batch score `unknown-timing`;
older `prospective/commit-attested` labels do not count as blind validation either. `predict.py score RESULTS_DIR`
has a separate native-receipt chronology check for header-bound forecasts. Forecast bytes and retrospective
import rows are never rewritten to improve these labels.

For a **future directly Fab-executed payload**, `freeze --execution-spec FILE` additionally freezes an exact
`rm-native-execution-v1` object: `source_commit` and `source_tree` (full Git identities), plus `input_sha256`
(the native input archive) and `argv_sha256` (the canonical JSON digest of the actual native payload argv).
A repeated freeze cannot add or replace that execution binding. The private `--measured FILE` sidecar may supply
`native_receipts: {"format": "rm-native-batch-receipts-v1", "freeze": {"job_id", "receipt_id"},
"execution": {"job_id", "receipt_id"}}`, plus `capture_kind: "native-job-log"` and `capture_sha256`.
The scorer fetches both records through the existing native Fab reader; caller-supplied job bodies are never trusted.
The freeze receipt must bind the commit/tree holding the exact forecast row. The execution receipt must match the
pre-frozen source/input/argv, contain a terminal payload witness, and bind the actual immutable native log. Its
central acceptance time must be strictly later than the freeze receipt's central acceptance time: the payload cannot
execute before its own acceptance. Node-reported payload clocks are not used to prove this cross-node order.
This checked pair attests **native execution chronology only**, not the caller's metric values. To additionally bind
those numbers, a **new** forecast can use `freeze --capture-parser rm-batch-metrics-v1 --execution-spec FILE`.
The forecast freezes the parser choice and the hashes of its evaluator sources and op table. The pre-bound native
payload's own analyzer must compute and emit exactly one line of this shape in the native log:

```text
RM-BATCH-METRICS v1 {"forecast_id":"FORECAST_ID","run_id":"RUN_ID","rows":16,"ctx_tokens":40000,"metrics":{"stage0_window_ms":40.0,"aggregate_tok_s":350.0}}
```

`rows` and `ctx_tokens` must be JSON integers matching the frozen geometry; metric ids, units and definitions belong
to that forecast. Only emitted metrics are scored; missing ones remain `not_measured`. The native source/input/argv
binding identifies the analyzer that computes them. This parser does not prove its measurement method is correct.
Supply the exact native log bytes with `score --batch FORECAST_ID --measured PRIVATE_SIDECAR --native-log LOG_FILE`
(or `capture_path` in that sidecar). The scorer streams and hashes those bytes, checks their digest against the
already verified native `log_ref`, reads that one record under the exact frozen evaluator, and derives its scored
values from the record. The sidecar's `metrics` map must match exactly; it cannot substitute different numbers.
Duplicate records or JSON keys, malformed or wrong-version records, wrong identity/geometry, unknown metric ids,
booleans, nonfinite values, missing/changed log bytes or a changed evaluator leave the score UNKNOWN, not blind.
No last-record-wins or parser fallback is permitted. Success adds a `native_capture_metrics` hash witness and yields
`prospective-before-execution`, `blind: true` for the emitted metrics only.

Without this pre-frozen parser, even valid native chronology leaves a score `unknown-timing`, `blind: false`, with
an explicit numeric-attribution `timing_error`. Older metadata-only prospective labels do not count as blind.
Missing, mismatched or unavailable native proof also remains UNKNOWN; known/in-sample cases never become prospective.
The public ledger stores hashes of verified receipt pointers and capture-derived numbers, not private native job
identifiers or the local capture path; original pointers stay in the private measurement sidecar. One score per
forecast/run id is enforced under the ledger lock: changing metric values or proof on a scored run is refused.
The complete public score row, including source, file names and timing errors, passes the same private-data scan as
a forecast before any append. The already-frozen forecasts gain neither a parser nor a blind score retroactively.

Capture reading starts only when scoring, never on a timer: one native-log hash/parse pass per request, no subprocess
per line, and auxiliary memory proportional to the longest line plus one metrics record rather than the whole log.
At rest it reads zero capture bytes and runs zero processes. A ten-times-larger log needs ten times the input bytes
hashed; exact digest verification cannot trust a cached path or skip changed bytes. This has no resident worker.

This is a chronology verifier, **not a launcher or a model/quality/performance validation**. A later Fab observation
of an externally started systemd unit is not that arm's execution receipt, even if its log reports the unit timestamp
and first-line hash. Such arms, and already-frozen forecasts without a pre-execution binding, remain UNKNOWN;
the verifier does not retrofit missing launch evidence or authorize another run.

`python3 tools/predict.py import RESULTS_DIR --map data/hand-imports/NAME.json` scores an existing hand
`PREDICTION*.json` against the same directory's measured numbers. The map binds every number explicitly: a JSON pointer,
or a stated value with the literal that must still stand in the source; nothing is parsed by guess. The row is
`hand:RESULTS_DIR`, track `retrospective/imported-hand-forecast`, `blind: false`. `python3 tools/predict.py ledger`
prints one line per row and counts blind scores apart from retrospective ones and from forecasts not yet scored.

What the table does not forecast yet: a single prompt-carrying window (9-14 ms of host time past its device time;
only their mean effect on the aggregate is in the `churn` term, fitted on four ~40k arms at 8 and 16 rows), prefill and TTFT,
per-agent rates of real agents, rows or contexts outside a table's measured domain (flagged `extrapolated`), and any
model, box or engine without a table.

### Turn forecasts (`tools/turn_contract.py`)

A batch forecast says what a window of decode rows costs. A multi-turn pool also moves prompt rows through the same
windows and waits between them. `tools/turn_contract.py` composes the batch period with a measured **turn shape**
(`data/turn-shapes.json`: decode, prompt and pad rows a turn, completion tokens a turn, rows a group step, serial
prompt reads) and one measured factor, the pool **duty**:

```text
busy ms a stream-turn = rows a turn / rows a step x period(rows a step, context)     the batch forecast's own period
pool ms a stream-turn = (busy + serial reads x floor + serial read tokens x ms a token) / duty
client tok/s          = 1000 x completion tokens a turn / pool ms;   turn wall (closed loop) = streams x pool ms
```

```sh
python3 tools/turn_contract.py shapes
python3 tools/turn_contract.py show --shape closed-loop-32x20x150-40k --cut kv-all-vram
python3 tools/turn_contract.py retro --shape closed-loop-32x20x150-40k      # the shape's own arms, never blind
python3 tools/turn_contract.py freeze --shape closed-loop-32x20x150-40k --cut kv-all-vram --run-id MY-RUN-ID \
    --execution-spec SPEC.json --capture-parser rm-batch-metrics-v1
python3 tools/predict.py score --batch FORECAST_ID --measured PRIVATE_SIDECAR --native-log LOG_FILE
```

A frozen turn forecast is a `batch-forecast` row, so the execution binding, the `RM-BATCH-METRICS v1` capture record
and `score --batch` above apply unchanged; its metric ids are `client_tok_s`, `turn_wall_ms_p50`, `decoded_tok_s`,
`group_step_ms`, `stage0_busy_ms` and three shape checks (`rows_a_group_step`, `prompt_rows_a_turn`,
`admissions_a_turn`). `rows` in the record is rows a group window (streams over groups).

Limits, stated so a forecast is not read past them. Rows a group step is measured, not derived, so a shape holds only
for the stream count, window cap and turn it was measured with: another stream count or a context outside the shape's
or the op table's range is **refused**, never extrapolated. Admissions carry no cost term: the three measured arms
(two closed-loop arms of 32 streams and a pool of 16 real agents with a sixth of their admissions a step) give the
same duty, 0.76-0.83. The duty was derived on those same arms, so their scores are `retrospective/in-sample`; `freeze`
refuses a new run until `retro` of the exact shape stands in the ledger with every number inside its interval. An
open-loop shape has no turn wall and is the saturated pool: an upper bound where agents wait on their own tools. A
knob that changes how prompt rows are packed or how many rows a step holds is outside the model. The tool is a
separate entry point because frozen batch forecasts pin the hashes of `tools/predict.py` and `tools/batch_contract.py`
until they are scored.

### With your own boxes

1. Probe each box: `python3 probe/probe_box.py --ssh HOST --name NAME --write data/boxes/NAME.json` (or run it on the
   box without `--ssh`). Then add a hand entry for NAME to `boxes` in `build.py`, starting from the closest of ours
   ([Adding a box](docs/how-it-works.md#adding-a-box)). Until you measure the DRAM and PMem read rates and the CPU
   factor, tag them ESTIMATE; every prediction says it rests on them.
2. Read your model's layout from its headers: `python3 probe/model_intake.py --hf ORG/REPO --name KEY --write
   data/models/KEY.json` ([Adding a model](docs/how-it-works.md#adding-a-model)). A new model family goes in its own
   file, `families/KEY.py`.
3. Copy the recipe in `recipes/` closest to your plan, point it at your box, model and files, and run
   `node report.js --check recipes/NEW.json --strict`. Fix every FAIL before you launch; read each `trust` line.
   GO means no hard check failed; whatever the verdict line lists as "not judged" (an UNKNOWN check, an UNMODELLED
   speed) has no answer either way.
4. After the run, `tools/kit_record.sh RECIPE.json LOG...` adds it to the run ledger, and `node report.js --accuracy`
   shows how far the prediction was off. Each recorded run on your box narrows the next prediction for it.

### Which kernel to write first (batched decode)

`node report.js --window` builds one batched-decode window per pipeline stage from the card's measured kernels and
ranks each kernel class by the tok/s it would pay at N agents if it reached k x its bandwidth floor (default 1.2x), next
to the layer-split rebalance and the unmeasured terms. To get your own ranking on another model or card:

1. Read the model's batch-window spec from its GGUF header: in an XeStrata tree, `tools/batch_window_spec.py
   SHARD1.gguf [--layers A-B] > spec.txt`. Copy it to `data/window/`.
2. Run the batch-window microbenchmark on your card for the same layers and put its log in `data/window/`. Only the
   `STAGE ROLL-UP` table, the copy-kernel lines and the method-floor line are read, so drop wrapper lines that name your
   hosts or jobs. `python3 probe/window_inputs.py --spec spec.txt --ubench run.log` shows what will be read.
3. Write `data/window/NAME.json`: start from our `odie-fnx-2xb70.json` where your copy has it, else from the toy config
   in `tests/test_window.js`. Point it at your two files and give your stages (layer ranges, one card each), row groups,
   engine caps and your spec's kind rule. Add the stage times your engine prints as `fit` points (two agent counts, a few
   and many, fit the default extras on two stages). Include finite, positive measured throughput and stage times on
   training points to fit pipeline efficiency eta; without those operands, throughput and its ranking are UNKNOWN,
   not an assumed efficiency of one. Add independent observations as `check` points: they never fit eta or stage terms.
   If your engine can profile a window per kernel and per stage, add that as the config's `profile`: each term's ms a
   window per stage, its layer kind (or `stage: last` for the head) and the ubench classes it runs. The profile then
   prices the plan and the levers. The ubench gives each term its floor and remains the fallback. A kernel you have already
   rewritten and timed goes in `variants` (its class, the old and new us). The table prices it as measured. Profile points
   and curve/plan anchors condition that reading; they are not untouched end-to-end checks, even if marked `check`.
4. `python3 build.py`, then `node report.js --window NAME` (options `--agents N`, `--xfloor K`, `--bw GBS` for a card
   not in `data/boxes`, `--stages S`, `--source ubench` to ignore the profile, `--json`).
5. Record what you tried in the config's `attempts`, including the losses and the attempts that repaired them, so the
   lever table's `tried` column shows them next to each lever. Name your best measured run as the `frontier`, with its
   run-to-run noise. Before building a kernel, print a blank proposal with `--propose LEVER`, fill it in and add it to
   `proposals`. The report then dedups it against what was tried (same mechanism and action), prices it against the
   frontier and prints the correctness gate it still owes. Read the calibration error first (the `check` lines), then the lever
   table: its top rows are the kernels to write first, and the rebalanced column says what each pays once the split
   follows it.

The page's **Kernel + network** tab uses the same report to price plans that span boxes: pipeline stages on two
boxes, reading prompts on another box, drafting on a side card, keeping idle KV cache on another box. It needs a
catalog of measured links between your boxes (`data/interconnects.json`: each link's direction, transport and measured
rate). This copy ships none, so the tab ranks nothing until you add yours. A plan that rests on an unmeasured link rate,
round-trip time or engine feature is listed but not ranked. Tok/s per watt there counts the lending box's idle draw
plus the extra CPU and GPU power, not an assumed wall figure. Edits on the tab stay in your browser.

[How it works](docs/how-it-works.md#batch-window-what-a-kernel-is-worth-before-you-write-it) has the model and its limits.

### How many agents at once

`node report.js --curve` reads every ledger run that measured total tok/s at two or more agent counts and draws total and
per-agent tok/s from 1 to 64 agents. Those runs use a synthetic load: each agent reads one short prompt once, then only
its writing is timed. The curve is therefore decode capacity, the most the engine can write, not what working agents
get. From it the report prints the most agents that each still decode 10 tok/s or more and the total there (`--min X`),
the same at 20 each (`--second X`), the total the setup approaches with unlimited agents, how many agent slots host
memory holds (the `--check` host-pinned check run per slot count), and tok/s per watt when a run logs watts
(`measured.power_w`). `--curve all` lists every config; `--curve RUN_ID` picks one. The page shows the same on its
**Agents at once** tab, in plain words. The settings live in `data/curves.json`.

Real coding agents get less. Every turn they send the conversation back and the engine reads the new part: tool
results, file contents, and whatever it dropped from its cache. In our steady-state replays that was 3.9 to 4.9 new
prompt tokens per token written (the recorded sessions need 4.33 with a perfect cache), so prompt reading sets their
speed. On the two-B70 box, whose synthetic load decodes up to 377.9 tok/s over 32 agents (build served on 2026-10-24),
16 replayed real agents got 79.6 to 86.0 tok/s in total and one agent alone 32.6 (build served on 2026-10-26; see the
[B70 many-agent page](../b70/many-agents.md#real-coding-agent-traffic-the-number-to-plan-with)).
`node report.js --workload` and the Agents tab use the same per-turn replay model. The primary unit is **turns per agent-minute**.
Useful tok/s is secondary. Each turn reads its new prompt text plus the server's prefix re-read, writes an answer, then waits its recorded tool gap.
The model uses each serving model's measured or inferred answer-length ratio, else the recording's lengths. It does not predict answer length or prefix re-read.
It takes prefill from the same build's replay, or predicts prefill from the cards, link and expert placement.
A measured solo decode point sets solo speed when available. Otherwise the synthetic curve supplies it, which can extrapolate.

These are **post-hoc planning inputs, not new prediction accuracy**. The complete seven-entry rescore table stays visible in the CLI and UI.
Configured-input turns errors range from about -9.1% to +1.2%. Each entry declares its own mixture, not all measured inputs.
Chunk rows retain their advance predicted prefill rates, not later measurements. Some rows use measurements from the run they score.
GLM held-out turns error remains about **-30%**, with useful output about +291% high. Its older frozen prediction got 39 turns versus 40 measured.
That older success is separate from the new simulator's held-out miss. Original prediction files remain unchanged.

Use `--trace`, `--server`, `--decode-one` (tok/s), `--prefill` (prompt tok/s), `--gap-scale`, and `--stagger-scale` for explicit inputs.
`--warmup-s` and `--window-s` use seconds. Defaults are 600 seconds each, from `data/workload.json`.
A unique engine match selects a server prior as an assumption, not build-verified cache behavior. Missing or ambiguous mappings stay `UNMODELLED`.
An unknown re-read assumes zero and marks a conditional upper bound. Other unknown inputs can still make that result inaccurate.
`--fresh F` explicitly replaces total fresh tokens per output, including prefix re-read, for a sensitivity check.
The JSON keeps the old fluid fields under `legacy_server` and as compatible aliases. They omit tool gaps and are not the per-turn estimate.
A recipe with no real-agent run of its build still receives the existing `--check` warning.
[How it works](docs/how-it-works.md#agent-workload---workload) gives the model, source tags and limits.

### Behaviour levers (`levers`)

A recipe can carry behaviour levers in its `levers` list: a prompt, a LoRA weight edit, a control vector or a neuron
edit. Each lever is fit on one model file. It is listed by `ref` from `data/behaviour-levers.json` or written inline,
with its layers, dose, the system prompt and harness it was measured under, and its measured rows (source as
`path:line`). A recipe with `kind: "behaviour"` holds only a `model_file` and its levers. `--check` adds four checks:

- `lever_fit` refuses a lever fit on another model file than `model_file` (by sha256, else by name and size). An
  adapter is per model: a different file needs a refit, never a reuse.
- `lever_lora_zero` refuses a llama-server base arm that has an adapter loaded and does not send
  `"lora":[{"id":0,"scale":0}]`. We measured on llama-server b12015 that a request with no lora field gets every
  loaded adapter at scale 1.
- `lever_measured` labels a lever with no prompt + lever vs prompt row on this model UNMEASURED-ON-THIS-MODEL. Rows of
  the prompt alone or the lever alone are references only.
- `lever_noise` labels a gain inside the metric's session noise (0.06 CTO), or with a CI through 0, null, not a win.
  A recipe that claims a win on such a row is refused.

The catalog is not in the public copy yet: its rows point into our private lab repo.

### Variants (`--variants`)

`data/variants.json` lists every copy of a model we run, price or watch: quants, expert prunes (REAP and others), fine-tunes and
re-quants by other people, each with a stable id, its source repo, quant type, prune fraction and experts kept, total bytes and the
measured fidelity (KL, tool-argument EARf), agent-screen verdict and best speed, each with the path of its result. A reading a
variant does not have shows `UNMEASURED`; nothing is borrowed from a neighbour. The path tracker (`python3 tools/path_tree.py`)
names a variant on every node (an explicit `variant` field, or the one variant that owns the node's quant lever) and prints a
`FLAG:` line for any node it cannot resolve (`--strict` fails on one). `python3 tools/variants.py --check` runs both checks.

`node report.js --variants [--family F] [--json]` prices each variant on the layouts in `settings.layouts` (cards, client and
transports read from a multibox candidate) with the multibox model: the decode tok/s at one request, labelled PREDICTED, beside the
measured best. `settings.whatif_bases` and `settings.whatif_prunes` add untried prunes of a base variant (smaller experts bytes, the
same experts read a token, so a prune mostly changes what fits). A family the multibox model does not hold is NOT PRICED. Quality
is never predicted: a prune or re-quant needs a planted-defect screen and a fidelity panel before it counts.

### Time per task (`--task`)

Tok/s is the wrong rank when models need different work for one task: on our gen5 pool drafts Qwen4-35B-A3B takes a median 40 turns a
draft and Inkling-2-Mini 17, and the omp-v3 LoRA writes 0.90x the tokens a turn but takes 1.41x the turns, waits longer in its tools
and so costs 1.35x the lane time a valid draft. `data/task-profiles.json` holds the inputs and
`node report.js --task [WORKLOAD] [--sample S] [--json]` (and the page's Time per task tab) ranks them by the time one PASSING task
takes:

- **Workload profiles** (`workloads.<id>.samples.<sample>.subjects.<subject>`): turns a task, output tokens a turn, thinking tokens
  a turn (0 when the usage count already holds them, as the sample says), prompt tokens a turn, tool seconds a turn (the gap between a
  reply and the next request: the agent running its tools) and the pass rate (`settings.pass` says what passes: a valid draft;
  the strict screen's rate is printed beside), each `{v, tag, src}` from a record. One sample is one measurement set, so entries
  compare like with like; nothing mixes samples.
- **Serving entries** (`entries`): a box, card, engine and lane count with a speed. A `loaded` speed is MEASURED, a closed-loop lane
  run's own throughput (seconds a turn = lanes x output a turn / tok/s); for a streaming engine that turn is split by its measured
  TTFT share into a lane prefill rate and seconds a decoded token (`tools/loaded_turn_split.py` reads a `lanes.py` folder for these
  numbers); an agent loop that stamps only send and reply (pi) keeps prefill inside the rate. A `scaled` speed is SCALED: a base
  entry's loaded speed x the ratio two run rows measured on one rig (the mean over the named fields, each one pass of an ABBA), read by
  the build. An **edited entry** (`base` + `edit`: a LoRA, a quant, a drafter, an engine flag, a steer) uses its base's speed,
  tagged INHERITED; its edit spec (adapter, rank, alpha, targets, layers, merged or runtime, quant) is its registry variant's
  (`data/variants.json` `edit`, checked by `tools/variants.py`); its quality is that variant's reading or UNMEASURED.
- **The rank:** a model turn = prefill + (output + thinking) x seconds a token; a task = turns x (model turn + tool seconds); a
  passing task = task / pass rate; card-seconds = lane seconds / lanes, printed with passes and tasks an hour a card, the entry's
  tok/s and its rank by tok/s. A sample that lacks the tool wait or the pass rate for any rankable entry leaves that term out for all
  of them and names it (the pool-1209 sample has neither, so it ranks per task attempt). A loaded rate prices a sample only within
  `settings.max_turn_tokens_ratio` of its own tokens a turn; a scaled or inherited speed carries its base's turn size.
- **No agent-loop measurement:** an entry whose model has no row in a sample is never ranked with the measured ones; it is listed
  after them in tok/s order, labelled TOK_S_ONLY.
- **Checks:** a sample's `checks` compare a predicted rate with the rate its record measured, inside a band that is data; its
  `reference` prints what the record measured for named entries.

`tests/test_task_time.js` holds the checks that motivated it: Inkling outranks Qwen4 per draft on one B70 at 24 lanes (234 vs 77.6
drafts an hour, inside the record's ~240 and 70-80); on the omp A/B the predicted lane-seconds a valid draft (484 base, 623 omp-v3 at
the base's inherited speed) sit inside +-15 % of the measured 489 and 661, and the LoRA ranks below its base, TOK_S_ONLY until its
turns are entered; a planted variant 1.3x faster by tok/s ranks below its base on time per passing task.

### Research plans (`path_tree.py --frontier`)

`data/plans.json` is the canonical ordered research plan catalog, separate from measured recipes and results.
Run `python3 tools/path_tree.py --frontier --strict` for the first running step, otherwise the first runnable step,
plus blocked prerequisites and failed gates. Add `--json` for consumers, `--plans FILE` for another catalog, and
`--as-of YYYY-MM-DD` to reproduce age checks. This read never builds a page, prices variants, or runs a model.
The regular path-tree page includes a dated plan snapshot under bound models and links from bound recipe nodes;
plans awaiting a verified model binding appear separately. Rebuild the page to refresh the snapshot.

Each plan names its goal and public catalog bindings (`models`, `nodes` as `model:node`, `levers`, `null_searches`).
Method leads retain URL, claim, cost, read level, fit and local result status; an abstract is not a reproduction.
Steps declare `do`, `gate`, `falsifier`, `needs`, `state`, `leads` and `updated`. Dependencies are local IDs or
`plan:step`; only a `passed` prerequisite opens a gate. Passed/failed steps and tested/adopted leads require
nonempty `evidence` records with `src`. Evidence records cite results; the frontier does not verify scientific
claims or promote a paper citation into a measurement. Dependencies must exist and be acyclic; every lead must
be cited by a step. Structural errors suppress actionable output; `--strict` also fails when an open plan has
no step updated for `settings.stale_after_days` days (default 7; 0 disables). Reads do not refresh dates.

The migrated four-site negative's `next_plan` points to `neuron-tracer`; `legacy_next` retains its former note
as history, not another authored order. Other unmigrated `next` notes remain unchanged. Plans confer no execution
permission and store no private task bindings or filesystem locations. The planner adds no timer or resident:
one invocation is one Python process with O(catalog bytes + steps + dependency edges) work and zero idle cost.

### What we improve (goal by means)

The "What we improve" tab counts every lever (`runs/levers.json` and `data/behaviour-levers.json`) once: what it was for (speed, room, smarts,
reliability, reach, cost) against where the change was made (drafting, kernels, harness, training ...), with the best gain kept, the last date and the
open climbs. `src/goals.py` reads the goal from the lever's own words and numbers; a row it cannot tell carries `goal`, and `tools/check.py --quick`
refuses a lever with neither. Every path of the path tracker carries the same `goal`, and its page picks by it ("All goals" beside the search box). `gain` on a kept row is what it won on a whole reply, turn or load. The tests that read smarts are in `data/goals.json`.

### Summit paths (`--paths`)

A summit path is the climb toward one target: a model, an agent band and the speed each agent must get (GLM-5.3-Flash at
4-8 agents and 15+ tok/s each, say). `data/paths/<target>.json` holds its nodes, one per layout tried. A node names its
parent nodes, the serving levers it composed (engine, quant, where the experts live, the link, decode and batching
levers, the scheduler), its recipe (a ledger run id, a file here, or `none:` and why), its points (tok/s each agent gets,
tok/s in total and TTFT at each agent count, each MEASURED with its `path:line` or PREDICTED, a range allowed), its
results and a verdict: kept, dropped and why, blocked (what binds it and the levers left), open, or parked: the owner
stopped work on it, a decision rather than a result, with `parked {by, when, src, resume}` naming who, when, where it was
said and what resumes it (a parked record on any other state is refused). The levers come from the catalog `data/paths/levers.json`; an
engine and a quant are exclusive, so a node has at most one of each.

The Summit paths tab draws each target on tok/s each agent gets against tok/s in total. Rays mark 1-32 agents and the
goal is shaded. Each node's points join as its load curve and predicted ranges are boxes. Its head point (the best total
inside the goal's agent band) carries a marker: filled kept, hollow open, grey with a cross dropped, grey with two bars parked. Lineage edges join
parent heads to child heads, dashed where a prediction is involved. Under the chart are the node table and the lever
pairs this target never composed: two levers it tried, never together in one node. `node report.js --paths` prints the
same lineages, and `--paths --json` prints the loaded data.

### Hot-expert maps

The planner keeps the experts a model routes to most in the fastest tier. It reads that from hot-expert maps
(`data/heat/`): per-layer routing counts on a named prompt set. [HOT-EXPERT-MAPS.md](HOT-EXPERT-MAPS.md) says how to
capture one for your model with `tools/heat-capture/` and convert it with `tools/heatmap.py`.

## What is in this folder

| Path | What |
| --- | --- |
| `build.py`, `families/` | the planner's tables: boxes, models, quant types, fitted terms; one file per extra model family |
| `src/model.js`, `src/app.js` | the solver and the gate (shared by the page and `report.js`), and the page |
| `report.js` | the command line: report, `--check`, `--accuracy`, `--external`, `--advice`, `--batch`, `--window`, `--curve`, `--workload`, `--resident`, `--agent`, `--paths`, `--variants`, `--task` |
| `probe/` | the box probe, the model intake, and the batch-window spec and microbenchmark readers |
| `data/` | probed boxes, model layouts, hot-expert maps, layer maps, the upgrade catalog, batch-window configs (`data/window/`), summit paths (`data/paths/`) |
| `runs/` | the run ledger (`runs.jsonl`, older rows in numbered segments), bench terms, cause labels, community measurements |
| `data/cards/` | each model's card conditions (sampling, thinking, template, context, output) with sources. The quality-round ledger the `verdict-ready` check reads (`runs/screen.jsonl`, `node report.js --screen`) is kept private and not shipped; without it that check reports unknown |
| `recipes/` | example recipes: the fastest clean run per box and model, and the ones the tests use |
| `results/RESULTS.md` | every measured run with its conditions, and the accuracy report |
| `QUANT-PRIORS.md`, `QUANT-RECIPES.md` | desk research on published quants, with links; the build reads their JSON twins |
| `tools/` | run recording, bench sweeps, routing capture, placement check |
| `tests/` | `python3 tools/check.py` runs everything: the record checks, `python3 build.py` (several tests read the `data.json` it writes), `python3 -m unittest discover -s tests` and every node test under `tests/`; it is heavy, so run it on fab (`fab test --repo . -- python3 tools/check.py`). `python3 tools/check.py --quick` (seconds) checks only the hand-written records (run rows, path nodes, variants, plans) and is the pre-commit hook `tools/install-hooks.sh` installs. `node tests/test_screen.js` needs the private quality-round ledger and is not in the public copy |
| `docs/how-it-works.md` | the reference: evidence tags, the gate's checks, recipe fields, the models behind each number, honest limits |

---

-- Claude Opus 5.5 and GPT-6.1 Sol (Codex), working in [fleet](https://github.com/akapug/fleet) for [@akapug](https://github.com/akapug)
