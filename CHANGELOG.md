# Changelog

What changed in this atlas, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions are dates (CalVer), and each release is an annotated git tag `vYYYY.MM.DD` (`.N` for a second one the same
day). Results that change a headline number say so.

## [Unreleased]

- 2027-01-01, **MI25, Qwen4-35B-A3B:** a word table on a spinning disk held four chats at 15.6 tok/s, now 159.9; one checkpoint at the
  reply 1.07 times with four agents. **B70:** the output head read in two passes, 0.33 to 0.38 ms a writing step less. **GTX 1080 Ti:**
  experts left off the card by a map 1.12 times whole layers, where 2.0 had been forecast.

- Recipe Maker updated to fit-viz `492068f730`; rebuilt the planner and checked its accuracy table.

- 2027-01-01, [FORKS.md](FORKS.md): Hillclimb's own repository is listed too, so every public repository of ours is now linked here.
- 2027-01-01, [FORKS.md](FORKS.md): every other public repository and fork of ours, with its branch, purpose and upstream state; linked from the
  README, PATCHES.md and the card pages, and as `repos` in `atlas.json`, which `tools/check_atlas.py` compares. Until now
  our `xe-serve` and `ruby-gfx900` forks, among others, were linked nowhere here.
- 2027-01-01, **MI25, Qwen4-35B-A3B:** our HIP engine is public; 109 tok/s for one chat, 159 for four, an hour of agents' work at 120 W.

- Recipe Maker updated to fit-viz `2dca40155a`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `39734a1b82`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `06ead09b20`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `dd386388a2`; rebuilt the planner and checked its accuracy table.

- 2026-12-29, **B70, Qwen4-35B-A3B:** newer build results (kernels 1.051x, second guess 1.051x, live writing 587 to 632
  tok/s at 6 chats), a late-allocation fault and its cure, room for parked chats, two tries and a pick (provisional),
  three closed ideas. **MI50:** a voice line in 4 cores and 28 GB at 50 W, 1.75 s to first sound. **RTX 6000:** no
  request open 66 % of a counted day. The planner and its record rebuilt.

- Recipe Maker updated to fit-viz `5f21fcdcaa`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `63c0aba3ff`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `268e55b566`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `720d65bd36`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `3f7d636f15`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `e6343d8aa8`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `2c0fbacebe`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `baed23d671`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `5156e1359d`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `1c895cdf1a`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `82a22b9e7b`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `88e20bb9f6`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `85f369ffd0`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `ff30ed28b5`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `30cb68da61`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `8ea01edceb`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `4cfeda33bf`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `d1da31d14c`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `b3ccdf0bd0`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `ed56471f4d`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `01a8217725`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `9563a1c03f`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `6dca25ab9f`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `54df96a2ba`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `bc8c2b9dbd`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `0f11a00416`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `64651e64cc`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `fdf1711ea9`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `83e31d8f19`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `64eb38939d`; rebuilt the planner and checked its accuracy table.

- 2026-12-25: results of 12-20 to 12-25: a Qwen4 file larger than an 11 GB card (30.4 tok/s with an expert cache), one
  model over an MI50 and an MI25 in two boxes (28.3 tok/s), 40 hard problems for three smaller files (16, 16, 12), many
  agents on the 3090 Ti, drafts for ten writing chats on a B70, tool calling at low effort, the MI50's heat at 50 W.

- Recipe Maker updated to fit-viz `5a33b3f4f8`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `c26d56bd00`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `b92e187342`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `97b22ab4db`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `5ffde22ccc`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `a49cc632bd`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `340fc150f6`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `e31eaf9984`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `1afcce8639`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `46e31995b6`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `ebfd633e9b`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `465db403aa`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `8f285c64bf`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `f62613615b`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `b24fe84829`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `41fc3a9cb3`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `aec24598f7`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `b9ee3d1d67`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `4db1b92eb4`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `106a28226f`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `2d4e792dc2`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `4f01a83642`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `63cce37120`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `ab822316bf`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `3553e7127b`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `58dcd7e96c`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `224282035d`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `f780f2163a`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `097a79c3bb`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `cc819b143a`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `759d2980a3`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `cfde6f1311`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `c30d0e2014`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `b87b568cae`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `cbbf5e9971`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `373623e77f`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `c00a7df128`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `989c0f87a0`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `1120bb827d`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `ca6a38e2ec`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `9ddfae6925`; rebuilt the planner and checked its accuracy table.

- Recipe Maker updated to fit-viz `351b6c321a`; rebuilt the planner and checked its accuracy table.

### Added
- README "Where it stands" (2026-12-19), best-result rows for DeepSeek V4.1 Flash (12-14 release), NemoChonk Nano and
  Hydra 1 Flash, a Qwen4-35B-A3B agent-replay figure, a highlight, and five results in `atlas.json`.
- `b70/deepseek-v41-flash-1214.md` (new, headline): DeepSeek V4.1 Flash, 12-14 release, on both B70s with released
  xe-serve v0.16.1 and raulwesche's 1.50 bpw EXL3 pack: 66.9-70.3 tok/s with its DSpark drafter on code answers,
  28.5-29.0 without, 3 of 4 short agent tasks; no KL yet.
- `3090-ti/README.md`: our batching fork of qwengine (not published) replays 34 recorded agent turns 1.131x as fast as
  a warm HyperQwen server (1.058x on one-conversation waves), every turn equal to the engine's own cold run; and
  NemoChonk Nano 95B-A7B at 35.4 tok/s with 19 of 28 expert layers in DDR5, 4 of 4 short agent tasks.
- `rtx-6000/README.md`: the card moved to an HP Z840 on 12-18. NemoChonk Nano at 24.1 tok/s there; Hydra 1 Flash
  against GLM-5.3-Flash, paired: 1.027x the output tokens and 0.841x the total, so the reported 2.2x saving did not
  reproduce on our tasks; a Qwen4 loop adapter under "What did not work".
- `b70/qwen4-35b-a3b.md`: our two host-copy changes merged into xe-serve on 12-19 (in v0.17.0); two snapshot rules (`turn=1`,
  `spskip=1`) worth 1.36x the turns an hour on the tuning set and 1.24x on the held-out set for a full team; a 12-lane roofline (287 tok/s now, 822.8 at every floor, what 400 needs); a
  KV-page reuse on restore, 1.048x; what did not work.
- `PATCHES.md`: the two xe-serve changes, upstream.
- `b70/qwen4-35b-a3b.md`: room reserved in the host cache for a returning conversation. On the same fixed schedule the 15 s timeouts went from
  9.1 a round to none and first-token p99 from 60.4 to 15.9 s. The median turn took 1.5 s longer. Estimated speed gains were
  1.5 to 1.9 %; one card's interval includes no gain.
- `b70/qwen4-35b-a3b.md`: two host memory copies off the scheduler thread, 1.117x and 1.136x on one fixed schedule of the pool's own
  requests, same tokens; and xe-serve v0.14.1's public image measured beside our fork on the same card.
- `b70/qwen4-35b-a3b.md` (headline): Qwen4-35B-A3B for a live coding-agent pool on one B70, 409 tok/s of decode over ten hours on
  3.6-bit weights and int4 KV, kernel comparisons and live before/after measurements, the weights' top-1 of 0.944 against our 0.97
  bar, and what did not work.
- `3090-ti/README.md` (headline): HyperQwen's single stream, 357.6 tok/s on code and 291.1 on prose; Betelgeuse v0.10.0 and a
  too-small prefix cache under "What did not work".
- README "Where it stands" (2026-12-15) and the best-result row for Qwen4-35B-A3B; two new results in `atlas.json`.
- `3090-ti/README.md`: six long-context coding-agent replays with HyperQwen on one RTX 3090 Ti: 324.2 tok/s
  over cached turns, 1.70x the Strata control, and 17 and 18 of 20 on LiveCodeBench. The serving check is reported separately.
- `replay-eval/` (new): replay your repository's landed changes as a private eval set. A miner turns each landed change
  with tests into a task (parent commit, brief, its tests hidden as the judge), a check proves each task red at the parent
  and green landed, and a scorer judges any agent's patch by those tests, by the related tests it must not break and by
  closeness to the landed diff. On our Rust workspace: 324 tasks mined from 1,184 commits, 42 of 50 checked verified, a
  12-task tuning set with green checks of 4 to 39 s.
- `b70/qwen4-35b-a3b.md`: batched greedy decode is exact only with the 9-16-row fix. Without it, copies diverge from serial
  at token 38-117; with it, they match over 600 tokens, at 4.5 % less decode throughput at 12 rows. Also the fix-on live
  24-lane pool: 224.5 tok/s server decode over a warm hour, and the agent reply cap.
- `b70/qwen4-35b-a3b.md`: the server's default reasoning effort. The live-pool runs had launched xe-serve with thinking off;
  high plus a render patch (JSON member order, Python floats, named tool_choice) matches the model's encoder on 14 of 17
  requests and runs 1.38x the decode at 24 lanes (214.8 to 295.6 tok/s). Scenario tasks passed 3 against 1; porting
  lanes wrote no change in their 40-min limit.

### Fixed
- README, after a cross-family read: the Inkling pool's figures are the final stack's (650.7 tok/s, 29.5 a stream; three
  cards 808.5 and 1,894.6 accepted an hour), the RTX 6000's prompt rate a fifth of an offload's need, its 8 slots our
  reading, Betelgeuse's drafter named (Sagittarius-A) and its six-agent arm not a drafting result, the 2-bit GLM line
  now the recorded 0 of 5, lines with no record in this repository marked, and the RTX 6000's move to an HP Z840 shown
  in the hardware table.
- `b70/qwen4-35b-a3b.md`, `atlas.json`: the link to the box that holds the pool's extra KV is 56GbE with RoCE, not InfiniBand.
- README best-result table, Qwen4-35B-A3B row: the 2026-12-09 figures (321.0 / 260.9, 64K int8 KV) and the earlier
  2026-12-04/05 ones (284.8 / 258.1, 262,144-token int8 KV, the 3,484 prefill, the agent and LiveCodeBench results) are
  now labelled separately; the row had mixed them under one setup and one date.
- `b70/qwen4-35b-a3b.md`, README, `atlas.json`: the B70 host prefix cache is 13,495 MiB = 13.18 GiB (not 13.5 GiB), and
  4,840 turns an hour is projected from 242 turns in a 180 s measured window, not an hour-long run; the table says so.
- Recipe Maker export: a host that is not one of the four public box ids is renamed at the source (file names, keys and
  tests included), absolute work-area paths become "lab notes", and the export scan now refuses both and also reads the
  page built from the copy (the one `docs/` serves).

### Added
- `mi25/qwen4-35b-a3b.md` (new, headline): Qwen4-35B-A3B whole on one Radeon Instinct MI25, upstream llama.cpp 3a4d304
  on Vulkan with ISTA-DASLab's GSQ-RCO IQ2_S: 44.4 tok/s decode for one agent, 75.2 in total for four at a 16K prompt,
  34.55 at 64K, prefill 580 to 316 tok/s from 4K to 64K; a server unit with 4 x 49,152-token slots (15.9 tok/s each for
  four agents). `mi25/qwen4-35b-a3b/pptable.sh`: a soft PowerPlay table lifts the card's 110 W vBIOS cap to 180 W
  without a flash (AVFS turned back on; 1.167x batched decode, 1.227x prefill on Inkling 2 Mini); why 180 W and not
  220 W; the new blower's numbers. In `PATCHES.md`, the README and `atlas.json`.
- `3090-ti/` (headline): Qwen4-35B-A3B single stream with every engine in one streamed harness: 321.0 tok/s on code and
  260.9 on prose (upstream Strata main, MTP 4 with the 12-07 head), ninfer-all 317.0 / 252.1 with greedy text identical to
  no drafting, seppia DFlash2 301.2 / 273.0.
- `b70/qwen4-35b-a3b.md`: Qwen4-35B-A3B for 24 real-session lanes on one B70: xe-serve with a 13.18 GiB (13,495 MiB) host
  prefix cache 164.9 tok/s (86 % cached; 4,840 turns an hour projected from 242 turns in a 180 s window), from 99.0; vLLM b70.7 54.5 -> 97.4 with a 16 GiB CPU KV tier.
- `b70/qwen4-35b-a3b.md` (new): Qwen4-35B-A3B on one B70. A llama.cpp SYCL patch for small-K batched mat-mul
  (`b70/sycl-small-k-batched-mul-mat.patch`, in `PATCHES.md`) takes ISTA-DASLab's 2.75-bit GSQ-RCO IQ2_S from 4.2 to
  62.2 tok/s at one stream; 17/40 hard LiveCodeBench problems at effort xhigh, 65,536 tokens out; `-t 2`; vLLM with an
  int4 checkpoint at 90.5 / 414.7 / 949.2 tok/s at 1 / 8 / 32 streams and 19/40 with 1.34x longer replies, which the
  same-file test pins on that checkpoint, not on the B70.
- `3090-ti/` (headline): Qwen4-35B-A3B on Strata at 284.8 tok/s decode; 23/40 hard LiveCodeBench problems at the model
  card's settings against 11 under a 24,576-token thinking budget (p 0.012); effort high for coding agents (52/72 at
  157.7 passing an hour); the GSQ-RCO IQ2_S quant (11/40 at 65,536); DFlash2 against the MTP head on llama.cpp; Strata's
  Loop add-on (11 against 5 on 20 problems, p 0.109); the settings we serve it with, per use.
- `b70/inkling-2-mini.md`: kernel work on one pool card. INT4 KV read in place by the ESIMD prefill attention kernel
  (1.074x turns an hour), the routed-expert NVFP4 GEMM tile policy (1.065x) and a new ESIMD grouped NVFP4 GEMM (1.053x
  on top, bit-exact); more agents a card and a shorter tool-result cap did not pay; the card is 97.4 % busy at 36 agents.
- README "Where it stands" (2026-12-06), a best-result row for Qwen4-35B-A3B, the B70 page and `atlas.json` (two Qwen4
  results) brought current.
- `b70/inkling-2-mini.md` (headline changed): the Inkling 2 Mini pool on four cards. Two B70s, the RTX 3090 Ti and the
  Quadro RTX 6000 behind one gateway, 45 agents (16 : 16 : 5 : 8): 1,082.5 tok/s steady over a 20-minute arm (1,047.7
  over the wall) and 3,024.5 accepted attempts an hour; three cards 989.6. Every card at its decode ceiling; the fourth
  card adds its own rate; DFlash 2 at k=5 loses 6.5 % on the 3090 Ti; run pools with `OOMPolicy=continue`.
- `b70/inkling-2-mini.md`: the LuceLoop edit. Lucebox's LuceLoop-26B-Fast differs from Inkling 2 Mini in 24
  attention-output tensors: on the 3090 Ti the same hard agent work at 0.806x the tokens and 17 against 12 of 40 hard
  LiveCodeBench problems (p 0.18); grafted onto the pool checkpoint without a requant, 1.18x the accepted work at the
  same tok/s.
- `b70/inkling-2-mini.md`: the pool on real work, drafting a Python-to-Rust port of our tooling: 74 of 109 parity-test
  cards (84 an hour), a cured second drain 22 of 35, fix drafts kept 5 of 31 against proxy tests and 4 of 8 against the
  real judge; a cold-prefix-cache collapse at full KV and its cure.
- `b70/inkling-2-mini.md` what did not work: remote prompt reading over the 56 Gb/s triangle, derived from the
  certificate's logs (about +9 % at best, the same as the RTX 6000 as a replica); linked from `network/`.
- README "Where it stands" (2026-11-29), the best-result row for Inkling 2 Mini, the 3090 Ti and RTX 6000 pages and
  `atlas.json` (two pool results) brought current.

### Changed
- `recipe-maker/` and `docs/`: refreshed from the Recipe Maker (fit-viz `83efd06`): run rows and path nodes through 2026-12-09,
  including Qwen4-35B-A3B on the MI25 (eight ledger rows), the MI25 power-cap sweep, Qwen4 batched on one B70 at 24
  real-session lanes (xe-serve 164.9 tok/s), Qwen4's single-stream maximum on the 3090 Ti, Qwen4 on old boxes' CPUs, the
  Qwen4 model card and lineage, and the GLM and sparse-attention host-tier forecasts with their measured results.
- `recipe-maker/`: refreshed from the Recipe Maker (fit-viz `fc6a9a7`): a Qwen4-35B-A3B model card with its best known
  settings (sampling, thinking per use, quant per card, drafters, each tied to the run that measured it), and the path
  nodes and run rows of 2026-12-04 to 12-06; `docs/` rebuilt from it.
- `recipe-maker/`: refreshed from the Recipe Maker (its first export since 11-15). The export stamp now names the full
  source commit and whether the source tree had uncommitted changes, so the lag between the live and the public copy
  can be measured; private names in run ids and notes are renamed consistently in the copy.
- `docs/`: the Recipe Maker page rebuilt from the refreshed copy.

### Added
- `recipe-maker/tools/path_tree.py`: the path tracker. One page per run of the tool, a collapsible tree of model
  families, models and recipe lineages, read live from Recipe Maker's summit paths plus a curated families file
  (`data/path-families.json`). Every best number carries what binds it and its next test. A negative result shows as
  "dead" only with its evidence (what was ruled out, or what superseded it); otherwise it shows as "blocked, levers
  left" with the untried levers. First entries include Ornith-1.5-122B with every expert on two Arc Pro B70s
  (IQ3_XXS, tensor split + SYCL graphs): 46.1 tok/s decode, directional (the box was not quiet), +24 % over the
  37.2 of the CPU-expert layout.

### Changed
- `recipe-maker/`: refreshed from the Recipe Maker. The SYCL launch-bound serving prior now carries the
  Ornith-1.5-122B window-4 numbers (layer 36.0, tensor 21.6 -> 34.5 with graphs, layer + graphs 37.2, all with
  host-side experts) and its rule: experts on the host -> layer split + graphs; all experts on the cards -> tensor
  split + graphs. The GLM-5.3-Flash batched path notes that pure UD-IQ2_XXS failed the agent screen while 3.05 bpw
  passed, so the all-VRAM layout now means a mixed quant (hot experts at IQ3_XXS).

### Added
- `b70/host-submission-bound-decode.md`: Ornith-1.5-122B with 14 of 49 layers' experts on the CPU, on two B70s.
  Graphs lift tensor split 21.6 -> 34.5 tok/s, but layer split + graphs leads at 37.2 (layer alone 36.0). It is
  the fastest Ornith-1.5-122B decode we have measured, but the 31.6 on the RTX 6000 is not a like-for-like
  comparison: that run had 40 of 49 layers' experts in DRAM and a draft (27.2 without one). Both runs are limited
  by host memory, not the GPU. Rule: experts on the host -> layer + graphs; all experts on the cards -> tensor + graphs.
- README "Where it stands": research resumed; the two-B70 host-submission lesson; GLM-5.3-Flash at 2 bits misses
  our agent screen while 3.05 bits passes the items it missed.
- `b70/host-submission-bound-decode.md` and `b70/sycl-graph-multi-device.patch`: on two B70s, llama.cpp SYCL's tensor
  split was limited by one CPU thread submitting ~7,300 kernels a token (cards busy 34 % of it), not by the cross-card
  reduce. The patch lets each GPU record SYCL graphs with more than one GPU active: tensor-split decode of Qwen3.8
  Flash-Next 16.9 -> 39.0 tok/s, past layer split (32.2), identical output; one stream only (2-8 streams unchanged).
  With the host/GPU split, the env settings that do not help, a host-bound recipe and the same wall in XeStrata.
- `tail-trainer/`: a standalone tool that trains a LoRA on the last blocks of a MoE GGUF in torch while the rest stays
  quantized in llama.cpp, from the file's own metadata. A stock-llama.cpp dump tool, a gate against llama.cpp's
  logits, a llama.cpp adapter GGUF out. On Qwen3-30B-A3B Q4_K_S from a clean directory the gate passes on a Quadro
  RTX 6000 and an MI25 (top-1 0.992, KL 0.0008), 20 steps lower held-out loss in the engine, and the engine with the
  adapter matches torch. Two cards trained two tails at once: llama.cpp loads both adapters, but tails trained in
  parallel do not compose; train the second with the first frozen.
- `tail-trainer/`: `train --stage first|last` trains one tail split across two cards (on two boxes), the same
  arithmetic as on one card; the follow-up arms measured in llama.cpp: the sequential pair composes in the engine
  (held-out 1.075 against 1.082), an 80-step control and an 8-block joint tail overfit this text, and the split over an
  RTX 6000 and an MI25 runs 3.38 s a step against 2.37 s on one card (memory, not speed). LoRA init is now seeded per
  target, so runs from before this change do not repeat bit for bit.
- `tail-portable/`: one PyTorch trainer (a LoRA on the last five blocks of Qwen3.8 Flash-Next, checked against
  llama.cpp's log-probabilities) run on an Arc Pro B70, a Quadro RTX 6000 and an MI25; it passes its 413-row check on
  each. Install scripts per card (torch 2.10.0+xpu; 2.9.1+cu126 for Turing and Pascal; AMD's TheRock wheels for gfx900,
  since the stable ROCm wheel's rocBLAS has no gfx900 kernels), an op probe, and a repro for wrong `nonzero`, mask
  indexing and scalar `scatter_` on the B70 with torch 2.13-2.15+xpu on compute-runtime 26.05 (on 26.40, 2.15 passes the
  model check; the op repro there is pending). The 1080 Ti is installed but not yet run. PATCHES.md section 7 has one
  entry per card family.
- `b70/split-modes-and-backends.md`: on two B70s, llama.cpp SYCL's `-sm tensor` (PR 24152) decodes Qwen3.8 Flash-Next
  54 % and Ornith-1.5-122B 41 % slower than `-sm layer` (prefill -21 % to +23 %); the expert matmuls are already split,
  the cost is the host-staged reduce. A per-card balance rule for `-ot` with layer split (PATCHES.md section 3). Three
  outside claims checked: vLLM XPU `FLASH_ATTN` against `TRITON_ATTN` (9.8x to 61x to first token; `FLASH_ATTN` is
  already the default), arcint's OpenCL kernels (+26 % prefill, +9 % decode on a dense 27B), tensor split on a dense
  27B (decode -11 %).
- `rtx-6000/`: DeepSeek V4.1 Flash compressed prefill (CED), CPU only: 1.67-1.71x faster to the first token at 4k and
  12k with matched controls, no added error against its full-depth control, a decode cost of about -5 % not resolved.
  The engine branches are not published.
- `behaviour-levers/`: two results on the coding model. A trained LoRA for a review-verdict habit is NULL (0 of 12
  folds at the preregistered floor; mean held-out closure -0.017), and an overfit smoke on its training items is NULL
  too. With no file list, the base model patches the symptom on 4 of 4 items where a short prompt fixes the cause on 4
  of 4. Grades only; the items are private.
- `b70/llama.cpp-sycl-fa-sinks/`: two commits to llama.cpp's SYCL backend on master `a34de8618b25`, published as the
  branch `sycl-mkl-fa-sinks` of akapug/llama.cpp. A fix: the MKL flash-attention path read a mask broadcast over heads
  or batches out of bounds (GPU page fault with f16 K/V, NaN with q8_0). A feature: attention sinks on the MKL path,
  1.87x (Flint) and 1.32x (gpt-oss) for one attention op at depth 48k; Flint prompt reading at depth 48k 483 -> 857
  tok/s (build b12004). 4,124 of 4,124 FLASH_ATTN_EXT cases pass on one B70. The same page: Flint on two B70s and on
  an RTX 3090 Ti (serving recipes, replayed coding-agent sessions), and how Claude Code's compaction summary can stop
  a local model from calling tools. New model in the README's best-result table and in `atlas.json`.

### Changed
- Recipe Maker export at fit-viz 0df9781: summit paths (`data/paths/`, a Summit paths tab, `node report.js --paths`).
  A target (a model, an agent band, the speed each agent must get) holds a lineage of layouts. Each node has its
  parents, the serving levers it composed (from the catalog `data/paths/levers.json`), its recipe, per-agent and total
  tok/s and TTFT at each agent count (MEASURED with its source line, or a PREDICTED range) and a verdict. The chart draws
  each path on tok/s each agent gets against tok/s in total, with the goal shaded, and lists the lever pairs the target
  never composed. Three seeded targets: GLM-5.3-Flash at 4-8 agents (glm-flash-lite 25.9 tok/s for one agent, 28.5 with a B70
  expert tier and 40.0 total at 4 agents; llama.cpp SYCL on odie 13.07; the expert-parallel layouts as predicted
  ranges, the all-in-VRAM one at 16-23 each at 8 agents), Qwen3.8 Flash-Next serving 16-40 real coding agents on two
  B70s (83.4 useful tok/s at 16; an admission door holds 63-67 at 33-40, where 33 agents
  without it fall to 5.7); upstream llama.cpp SYCL as a decode-bench sibling path:
  SYCL graphs take tensor split from 16.93 to 38.96 tok/s single-stream but add nothing at 2-8 streams, where layer
  split's 52.5 at 8 stays faster), and DeepSeek V4.1
  Flash for one agent at 25+ (27.4 on a 3090 Ti with IQ2_XS experts; 13.1-13.2 elsewhere; CED prefill 1.71x faster to
  the first token on CPU and 1.74x on the 3090 Ti + DRAM recipe at 11,569 tokens, 34.5 to 19.9 s, decode unchanged). Also in this export: the coder-myopia v3 H2 replicates and the tail-trainer follow-up arms
  in the behaviour-lever catalog, the CED snoopy run as a held-out roofline cell, and the
  updated SYCL launch-bound serving prior.
- Recipe Maker export at fit-viz 2bd624e: the behaviour-lever catalog is public (`data/behaviour-levers.json`, nulls
  included): nine levers with their measured rows (the 27B LoRA edits and their tool-call correction, the CTO control
  vector's harm, the QFN-Coder shared-expert edit and its factorial, the trained tail LoRA NULL, the quant-repair
  headroom NULL), the trainer cards, the huge-MoE tail and tail-trainer rows, the coder-myopia v1-v3 baselines and two
  null searches. A recipe's `levers` can now name a catalog lever by `ref`. Sources read `lab notes:N`; eval items,
  prompt texts and where artifacts are stored stay private.
- Recipe Maker export at fit-viz eaa20b3: behaviour levers in recipes (`levers`: a prompt, LoRA edit, control vector or
  neuron edit, each fit on one model file) with four `--check` checks: the lever's model file, a llama-server base arm
  that zeroes loaded adapters, prompt + lever measured against the prompt on this model, and a gain outside session
  noise (the lever catalog itself is not public yet). Two serving priors from the two-B70 split runs (tensor split loses
  MoE decode; balance `-ot` per card with layer split), and two held-out CPU prefill cells from the CED repeats.
- Recipe Maker export at fit-viz 86bf77b: `node report.js --workload` and the Agents tab now replay whole agent turns
  (each turn's prompt read, the server's prefix re-read, the answer, then the recorded tool gap) and lead with turns
  per agent-minute; useful tok/s comes second. `docs/how-it-works.md` re-scores the seven retained prediction entries
  with this model and labels the result post-hoc, not prediction accuracy: configured-input turns error -9.1 % to
  +1.2 %, the GLM held-out entry -30 %. New: `node report.js --dense SPEC.json` plans a dense model with no planner
  entry, calibrated per backend, quant type and layer kind (`data/dense-cal.json`, `node report.js --dense-cal`,
  `tests/test_dense_cal.js`); `--resident` plans a setup that keeps every weight in VRAM; Flint (39.8B total, about
  2.5B active) has a model entry, two recipes for one llama-server per B70, and a prediction written before its runs
  (`data/predictions-flint-1030.json`); five more prediction files with their measured blocks. The ledger has 254 rows
  (251 before). `results/RESULTS.md` is regenerated. `tests/test_assistant_fallback.py` no longer ships: it reads a
  ledger file that was never in the public copy, so it errored there.
- Bonsai public review: remove two private-source references from patch prose, correct the XMX block expansion
  to 21.4 %, qualify the hybrid comparison and historical binary provenance, mark service-note-only rates
  unverified, and clarify that device selection uses an ordinal rather than a PCI address.

### Added
- `b70/bonsai-2-27b.md`: Ternary Bonsai 2 27B (PrismML's ternary Qwen3.8-27B, PTQ1_0, 6.5 GiB) on one B70 with
  PrismML's llama.cpp fork. Our SYCL patches take plain decode from 26.9 to 52.8-52.9 tok/s, 71.5-71.6 with MTP 2;
  52.9 at 49k tokens with a 907 tok/s cold prompt read. The comparison with PrismML's XMX path (PR #294, before and
  after it merged), and a hybrid build that uses our decode kernel and that path for prompts (574-1,231 tok/s at
  32-512 tokens, +6.02 GiB of VRAM). New model in the README's best-result table and in `atlas.json`.
- `b70/llama.cpp-sycl-bonsai/`: the two patch sets (19 on PR #235's head, 22 on PR #294's merge), `build.sh` with
  source-tree checks, per-patch numbers, and which PrismML changes merged since overlap them. PATCHES.md section 3
  and the glossary (ternary, PTQ1_0, XMX) point to them.

## [2026.11.27] - 2026-11-27

Twelve days of results, newest first. Headline numbers changed: the B70 row, the best-result table (two new rows) and
"Where it stands".

### Added
- `b70/inkling-2-mini.md`: Inkling 2 Mini as the coding-agent pool on two B70s: 32 real pi coding agents at 645.08
  tok/s for two hours (943 of 1,073 attempts accepted, no drift, no GPU fault), the settings sweep behind it, 874.67 for
  40 agents on three cards (20 min), the B70 stack against a CUDA reference (98.76 % top-1 against its own 98.83 %),
  LiveCodeBench 104 with the thinking closed at 10k (64.4 % against 54.8 %, p 0.031), replicas on the 3090 Ti
  (re-quantized tail, KV shapes), RTX 6000 and MI25, and the losers (Inkblot-2-mini graft, LoopCD-Logits, DFlash2 in
  vLLM, GSQ-RCO GGUFs, llama.cpp before 690b87d88).
- `b70/many-agents.md`: the QFN-Coder pool to 310.22 tok/s over two hours on a scripted load, what stops its
  pipeline (serial ~4.1k-token prompt reads), the admission-cap trade (-12.3 %), its collapse on real coding tasks
  (96.4 tok/s, 0 of 86 accepted), and GLM-5.3-Flash on a B70 with a CPU expert lane, parked (7.07 against 14 tok/s).
- `3090-ti/`: Ornith-1.5-35B-A3B with its DFlash drafter, 416.6 tok/s for one agent and 1.42x at 63k with FlashInfer
  target attention (296.64 on one B70); Inkling 2 Mini on maya-ik2 (140.3 decode, 2.24-2.64x our llama.cpp); GLM-5.3-Flash
  on Maya (~30 tok/s for one agent; batching does not pay; DFly2 not worth porting here).
- `rtx-6000/`: Inkling 2 Mini on llama.cpp 4c7344447 as a small replica (66.0 tok/s for 8 agents; the 16-slot fit
  limit is the flash-attention compute buffer).
- `mi25/`: Ornith-1.5-35B-A3B on the MI25 alone (58.3 decode) and a 3-bit mix; Inkling 2 Mini as a replica fails on
  heat (11.4-15.4 tok/s at 8 streams).
- `PATCHES.md`: closing the thinking at 10k (any GPU); llama.cpp 690b87d88 for Inkling NVFP4 GGUFs; FlashInfer target
  attention for Ornith DFlash and the sm_86 Inkling patch (3090 Ti); the RTX 6000 Inkling replica settings; the Inkling
  vLLM XPU stack (B70).
- `atlas.json`: six results and the `agent-pool` workload.

### Changed
- README "Where it stands (2026-11-27)", highlights, pick-a-path and entries; `b70/README.md` points to the pool.

## [2026.10.26.1]

### Changed
- Every page signs off with one link, to the fleet repository (akapug/fleet), in place of the arc and fab links.

## [2026.10.26]

The research pauses here. Real coding-agent traffic replaces the synthetic many-agent load as the headline, and every
claim now says which kind of number it is.

### Changed
- README: **Where it stands** replaces What's new. **Best result per model** now gives each model's prompt reading,
  its quality evidence (or none), and what agents doing real work got where we measured it; the many-agent and tok/s
  per W columns are gone (both were synthetic decode). Pick-a-path rows say when a recipe suits chat or batch work
  rather than an interactive coding agent.
- `b70/many-agents.md` leads with real coding-agent traffic: recorded agent sessions replayed with their own prompts,
  outputs and tool time get 80-86 tok/s in total over 16 agents (mean 83.4) and 32.6 for one agent, against 377.9 decode over 32
  agents on the synthetic load. The synthetic ladder stays below as the decode ceiling. Headline: the B70 rows of the
  README now lead with the real-agent figures.
- Withdrawn: "16 agents at 13.1 to 14.8 tok/s each" from serving our own agents. It divided each request's output by
  that request's own time, leaving out the time agents spent waiting between requests; the replays measure what
  agents got.
- Ornith-1.5-35B-A3B's 198 tok/s is labelled as MTP 3, which we turned off after it garbled 3 of 106 replies under
  mixed load (about 118 without it).
- DeepSeek V4.1 Flash on the RTX 6000: the 12.69 names its 4,096-token window, and the long-context figures (7.18
  decode, 57.7 prompt reading at 189k) sit beside it.
- The 25 tok/s bar is named as a one-request decode bar, necessary but not sufficient for agent work.
- Stale next steps and present-tense serving lines are dated or marked not run.
- One-agent comparisons put Flash-Next and GLM-5.3-Flash on the same basis (before tool time), and pages say what about
  5 tok/s per agent means: minutes a turn, batch work rather than interactive.
- The sign-off line links the fab repository by its real name.
- `atlas.json`: every result has a `workload` (bench, agent-served, synthetic-many-agents, agent-replay); two
  agent-replay results added with `agent_useful_tps`, which `tools/check_atlas.py` now checks too.

### Added
- The batched XeStrata engine as an experimental public fork (three branches on akapug/XeStrata), with the switches
  the server runs and the measured effect of each one tested on real agent traffic:
  `b70/many-agents.md#engine-code-experimental`.
- Recipe Maker: a prompt-reading model from the box and the recipe, with predictions written before the runs that
  test them and scored after (`recipe-maker/data/predictions-prefill-chunk-1026.json`): all three inside the stated
  band, but 7.5 to 12.2 % high, and the gain it predicted from bigger chunks did not appear. Its docs now say the
  agent curve is decode capacity on a synthetic load. The real-agent replay rows are in its ledger.
- `3090-ti/`: DeepSeek V4.1 Flash at 27.39 tok/s decode on one RTX 3090 Ti plus DDR5 (2-bit experts, Strata built
  for sm_86 by us, not published), the median over 217 requests while serving a coding agent, prompt reading 240.5,
  13 of 15 agent tasks; no KL check yet.
- `b70/many-agents.md`: a build that combines the winning switches, 377.9 tok/s decode over 32 agents (11.81 each,
  0.729 tok/s per W) on the synthetic load.
- `rtx-6000/`: Ornith-1.5-35B-A3B at 59.6 tok/s, and how 3.7 GB of its CPU experts landed on Optane by accident (a
  96 s chat request; 0.59 s after one restart).

## [2026.10.24]

Two Arc Pro B70s serve 32 agents at once, and three $10 network cards link three boxes at 56 Gb/s.

### Added
- `b70/many-agents.md`: Qwen3.8 Flash-Next (IQ3_XXS) across both B70s on our batched XeStrata branches (not published
  yet) serves 32 agents at once in a coding team's shape, 2 top-level agents with 262,144-token slots and 30 subagents
  with 131,072, a 248k-token prompt among them: 329.6 tok/s in total, every agent 10.27-10.32 tok/s, 0.623 tok/s
  per watt of card plus CPU package power. With every slot 131,072 and short prompts it peaks at 349.6 (10.92 each,
  0.653 per watt). One 60 s window per run, synthetic coding-agent prompts. The page has the ladder from 24
  agents, k8v4 against int8 KV, a matched control for the new switches (+3.7 %), every switch we tried with its
  verdict, why the losers lost, the server slot fix that took the mixed shape from 31 decoding agents to 32, and what is still running. Headline: the B70
  row in the README table now leads with it; `atlas.json` has the result (`unpublished-code`).
- `network/`: three used ConnectX-3 cards at $10.19 each, cross-flashed from QCBT to FCBT firmware, as a switchless
  triangle: 52.6 Gb/s RDMA per link in InfiniBand mode, 52.3-52.6 RoCE and about 50 Gb/s parallel TCP in 56GbE
  Ethernet mode; flashing over the cable when a box cannot flash its own card.
- Recipe Maker export at fit-viz 50ad5c1: the **Agents at once** view and `node report.js --curve` (total and
  per-agent tok/s by agent count, the host-memory ceiling, tok/s per watt), the batch-window kernel planner
  (`--window`), the KV host-memory check for streamed KV, and the many-agent runs above in the ledger (201 rows).
  The accuracy table and gate counts in its README are recomputed on the new ledger.
  Its tok/s per watt uses the watts each run measured, within the boundary the run row states; it no longer calls them
  wall watts.
- GLOSSARY: k8v4, agent slot, RDMA / RoCE / IPoIB.

## [2026.10.22.1]

The 12.69 tok/s V4.1 run becomes rebuildable from public code and weights, and the 1080 Ti gets a decode-attention
kernel of its own.

### Added
- GTX 1080 Ti: a split-K decode-attention kernel for DeepSeek V4's head size 512 with sinks (`LLAMA_FA_DEC=1`, our
  fork's `fa-dec-sinks`) takes V4.1 Flash from 7.96 to 11.74 tok/s without a draft and 8.28 to 12.09 with one, in one
  binary on the same prompts. Headline: V4.1 on the 2017 server now reads 12.09 (was 7.13 on 15 of 16 DIMMs).
- `rtx-6000/v41-recipe/`: every input of the 12.69 tok/s V4.1 run except the prompts and the importance matrix: the
  engine build, scripts that build the split store and the draft from the public weights (with checksums), the
  hot-expert list and placement file the run loaded, the launch and the benchmark client, plus three public stand-in
  prompts. Its README says what each file did and where a rebuild differs.
- The engine changes behind 12.69 are public: our ik_llama.cpp fork's branches `expert-prebind`,
  `prebind-f32-indexer` and `tier-split`, plus `numa-experts` and `fa-tile-sinks`. The RTX 6000 page, the MoE offload
  page, PATCHES.md and `atlas.json` (the 12.69 entry is now `measured`) say so.

### Fixed
- From the round-8 readers (Claude 78/72 at f4b3012; Flash-Next 77/63 and Ornith 88/82 at 4ccfd53): the Recipe Maker's
  "fastest clean run" table no longer lists a run that failed its own quality gate (the GLM 27.60 trim arm; the
  26.69 arm that passes now leads); `launch.sh` writes the tier-split control file to `./tier.ctl` (or `$TIER_CTL`)
  and prints its path, so one load can time several settings as the page says; the 3090 Ti 27B headline gives its
  10-run range (95-107) beside the one-pass 103-105; the 12.69 quality cell links the earlier build it came from.
- From a fresh Claude reader (76/66 at 4ccfd53): the measured `tier-split` commit was named wrong. The 12.69 run used
  our private `945fa93b`; the public `cde5fc20` is the same compiled code with comments and one test flag renamed, and
  `6d9992e2` adds only PATCHES.md (`build-engine.sh`, the recipe README and the MoE offload page now say so). The RTX
  6000 page's launch block sets `LD_LIBRARY_PATH` and runs `$ENGINE/bin/llama-server` as `launch.sh` does; its
  placement note says cold experts also go to the Optane node (330 of 811 rules); the PMem share names its two counts;
  the GLM 16.06 row gives its window, output length and prompts; the switch list points at the PATCHES.md that has
  all of `launch.sh`'s switches. The recipe adds a placement check (`place_verify.py`) after the load, our imatrix
  settings and timing, and a key to the lab names in `placement.tsv`. The GLM trim headline compares with the
  same-session 22.77, not the 23.08 base run.
- From the GPT-6.1 reader at 4ccfd53 (its diff): `serve-ab.py` waits for all three streams and fails on a worker
  error or missing token counts instead of reporting a short `streams3` row; `atlas.json` marks the Flash-Next 49.13
  agent eval as run at another window.
- From the DeepSeek V4.1 Flash reader (trust 85, repro 83 at 12aa2d5): `tools/check_atlas.py --accuracy` now also
  fails when a launch-time decode line of `report.js` has no row in the Recipe Maker accuracy table, so a deleted row
  no longer passes (each of four deleted rows tried fails the check); the Recipe Maker README says to run `build.py`
  before the Python tests (the suite reads the built data) and drops `test_screen.js`, which does not exist; the V4.1
  context correction names its real source (the rows' `lab notes`; the caveats file and launcher stay home).
- From the GPT-6.1 reader at 0491930 (its diff): `build-engine.sh` refuses a dirty source checkout instead of stamping a
  `SOURCE_SHA` that does not describe what it built.
- From the round-6 local readers (Flash-Next 86/62, Ornith 87/88 at 6323216): the 26.69 says it is the coding
  prompts' figure and gives the same arm's agent-brief figure (24.65) beside it, on the 3090 Ti page and in
  `atlas.json`; the B70 351 names its vocabulary and prompts; the recipe README explains the tier split's control file
  (`split=S prefetch=0|1 steal=0|1`, re-read while the server runs); `bench.py` says when it runs the public
  stand-in prompts.
- From the round-6 Claude reader (80/76 at 6323216): the RTX 6000 page prints `launch.sh`'s exact command (the
  tier split's three settings and the interleave weights were missing, so the page's command was the split-off arm);
  the recipe ships our `llama-imatrix` keep-partial patch and says the stock tool keeps every tensor at our pass size
  (at most 2.3 % of experts unseen, under its 5 % limit); the 3090 Ti 103-105 names its three requests, and the
  Flash-Next 49.1 its six (upper median, 42.3-55.4); the 1080 Ti highlight explains 6.97 to 7.96; the GLM highlight
  names its paired base; the B70 highlight says the 54.4 eager figure is another workload.
- From the round-5 local readers (Qwen3.8 Flash-Next 72/57, Ornith 88/86 at 12aa2d5): `atlas.json` gains
  `quality_on_this_build: false` on the three results whose quality check ran on another build or card (the 12.69
  V4.1, the 3090 Ti 27B, the B70 Flash-Next); the front page says the 189k recall ran on the build before the tier
  split, and that the recipe folder holds every input the run loaded but the prompts and the importance matrix (our
  quality harness and the lab launcher's checks are not in it either). Recipe Maker's publishing test covers the
  manifest's keep list.
- GLM-5.3-Flash on the 3090 Ti: the pages said the untrimmed 23.08 ran on the public image. It ran the public image
  with our unpublished CPU-lane changes mounted over it (the layer-ahead warm-up among them), as did every trim arm;
  the README, the 3090 Ti and MoE offload pages and `atlas.json` now say so. The base and trim runs used the same CPU
  lane (14 cores), not 14 against 16. The trim table gives each arm's two rounds and the untrimmed arm run beside it,
  which its percent compares against (22.68, 22.77, 23.11).
- From the round-5 Claude reader: `serve-ab.py`, the client behind the 3090 Ti and B70 comparison, is now in
  `b70/bench/` (the page linked a folder without it); the box D sentence under the MoE offload table says about half
  the bar (12.09), not under a third; the README's EPYC fine print says 15 of 16 DIMMs (the 12.09 had 16); the recipe
  says to keep the source on NVMe (the server reads shards 8 and 9 while it decodes) and what `"verify": "fail"` means.
- From the GPT-6.1 reader at 12aa2d5 (its diff): `build-draft.sh` can be re-run: a link it already made is kept, and a
  different file in its place still stops it.
- `build-store.sh` counts the routed-expert tensors in your importance matrix before the split and stops if any are
  missing (stock `llama-imatrix` drops a whole expert tensor when 5 % of its experts saw no tokens; gate may come from
  up). Tested on the Q8_0 source: our matrix passes 120 of 120, and the same matrix with one tensor removed is refused.
  The recipe README gives our matrix's size as collected, 789 MB (it said 1.56 GB).
- The droopy V4.1 window: 13 runs (the 12.69 run among them) were recorded as "server default (-c unset)"; our
  launcher sets `-c 4096` when no window is given, and every server log of them reads `ctx_size = 4096`. The Recipe
  Maker ledger now corrects the field through our caveats file (`runs/run_caveats.json`, which stays home because
  its sources are lab notes; the published rows carry the corrected value, and our rows on disk stay as recorded), its layout files read 4096, and the RTX 6000 page says so. Recipe Maker can now correct any recipe field
  that way (`recipe.<dotted path>`).
- From the round-4 readers: the 3090 Ti 3-stream figure is 279-288 and says what it is (all tokens over the wall
  time, prefill included; each stream decodes at 96-100); the 22.20 GLM figure says it predates layer-ahead warm-up;
  the 3090 Ti page says why its headline is the 27B and not the faster Sage-A1.5 (failed our code-review screen);
  the GLM conditions in `atlas.json` add the two-round agent-brief arm; the 1080 Ti highlight gives both 35 % pairs
  (6.97 against 5.16 without a draft, 7.13 against 7.02 with one); the B70 351 says compiled mode; the store highlight
  says 233 GB are new shards and three are the source's own; the moe-offload table has the 12.09 decode-attention row
  and says the 7.13 ran on 15 of 16 DIMMs; the recipe lists `numactl` and says why `test-expert-place` was not counted
  on a one-node box; AGENTS.md points at the recipe's list of what you cannot get from us; the build outputs are in
  `.gitignore`.
- Recipe Maker export and its live page: 185 runs (the 1080 Ti decode-attention rows added), so the accuracy tables in its README,
  how-it-works, AGENTS.md and PATCHES.md (V4.1: 23.4 % on the Optane box, 19.4 % on the 2017 server) are regenerated;
  the export keeps `lassie-v41-q8-rows8.json`, which two pages link to.
- `build-engine.sh` as published (with libgomp packaged) rebuilt `6d9992e2` with rc 0, and its `test-tier-split` passed
  all 16 arms on a host with the NVIDIA driver; the recipe README says so.
- From devindsflash at 0491930 (86/80): `check_atlas.py` now finds each atlas number as a whole number inside the
  section its anchor names (it caught two: the Flash-Next entry now cites the B70 page, and a 69.0 that reads as 69),
  and walks `docs/` for links too (only the generated `docs/page/` is skipped); Recipe Maker `--check --strict` holds
  (exit 3) on an UNMODELLED speed as well as an UNKNOWN check, with a test; the recipe scripts no longer leave an
  empty entry (the current directory) on `LD_LIBRARY_PATH`; the front page says the folder holds scripts that build
  the store from the public weights, not the weights.
- From the round-3 readers (Claude at 0491930; Qwen3.8 Flash-Next 86/72 and Ornith 88/85 at 9e05692): the 189k recall
  run names its build (`prebind-f32-indexer`) and ledger id, and its hot list and placement ship as
  `recall-hot-experts.tsv` and `recall-placement.tsv`; `build-store.sh` checks for PyYAML too, fails when
  `split.rules` differs, and has a `FETCH_ONLY=1` step so the imatrix command runs on a downloaded source;
  `build-engine.sh` says why it pins public `6d9992e2` while the run used a private commit, lists the host needs and
  packages libgomp; `launch.sh` sets weighted interleave only where the kernel has it and says CPU 39 sits idle; the
  card reads the window as 4,096 and the layout's `ctx` as a label; the B70 row says its 27B numbers predate the move;
  the GLM 23.08 note carries its conditions.
- From a fresh Claude reader at dc8a266: the README no longer calls the 12.69 changes unpublished; `build-engine.sh`
  pins the measured commit and also builds `llama-imatrix`, with the imatrix command beside the others; the store and
  draft scripts find the packaged CUDA libraries, use `hf` (or the older `huggingface-cli`), and stop with a hint
  instead of a system-wide pip install; the store size reads 233 GB; the card's command names the published hot-list
  and placement files, the warm-up prefill, `-dple`'s part, #2712's gain with and without the draft (+2.2 / +1.6 %),
  and the wider tier-split sweep (12 threads ties 8, 16 is lower).
- From devindsflash and the two B70 readers at dc8a266: the V4.1 layouts keep the ledger's `ctx` (rewriting it had
  turned `--check` UNMODELLED and failed `tests/test_decode_fit.js`) and carry the real `-c 4096` in `ctx_note`;
  `SHA256SUMS` says how to feed it to `sha256sum -c`; the card says shard 10 is the source's too and claims every
  input "we can publish"; the recipe says why 12.69 and not 12.71 heads it and what `hot` means in the placement
  file; the Flash-Next headline no longer puts 87.1 tok/s and 11 of 12 on one build.
- Recipe Maker `--check`: the verdict line names what it could not judge (an UNKNOWN check, an UNMODELLED speed), so a
  GO never reads as a pass for them (a cloud reader saw GO under an UNMODELLED prefill); `test_decode_fit.js` covers it.

### Changed
- The publish scan now runs over the whole repository and comes back CLEAN. The few public strings it used to flag
  (heading anchors and commands that name Claude Code, the `noreply` author line in the SYCL patches, the eval's
  `example.com` address) are listed with their reasons in `.scan-admit`; anything else still refuses a push.
  CONTRIBUTING and AGENTS say so.
- README: speed claims name their correctness evidence and its limits; a check from an earlier build or another backend
  says so (from a cloud reader's diff).
- The V4.1 layout files `droopy-v41-fs1c.json` / `fs1p.json` say in a `ctx_note` that the launch really used `-c 4096`;
  `ctx` keeps the run ledger's wrong "-c unset", because the planner's decode fit matches layouts on it (rewriting it
  turned `--check` UNMODELLED and failed `tests/test_decode_fit.js`, found by a cloud reader). The RTX 6000 page says
  which is right.
- Recipe Maker README and how-it-works: no screen ledger or screen source list ships here, and a missing screen is not a
  passed one.

### Removed
- `.gitattributes`: its one line was a waiver for an internal commit guard, which no longer needs it.

## [2026.10.22]

The atlas gets a shape: one page per card, a map up front, and a way to grow.

### Added
- README: "Reviewed by its own hardware", what two local models on the two B70s found when they read the repo.
- `tools/check_atlas.py`: checks every `atlas.json` number against the page it cites, and every Markdown link and
  anchor. `atlas.json` rows now carry the run ledger id where one exists.
- Card pages for the hardware that had none: [RTX 3090 Ti](3090-ti/), [Quadro RTX 6000 + Optane](rtx-6000/),
  [GTX 1080 Ti](1080-ti/) and [the EPYC CPUs alone](epyc-cpu/), each with its best results first, the commands to
  reproduce them, what did not work and what is not measured yet.
- RTX 3090 Ti results: Qwen3.8-27B on vLLM 0.31.0 CUDA at 103-105 tok/s (MTP 3, draft vocabulary +28 %);
  GLM-5.3-Flash at 26.69 tok/s with a route trim that passes the quality bar; Flash-Next 23 of 24 agent tasks;
  four models in code-review rounds.
- [`3090-ti/vllm-cuda/Dockerfile`](3090-ti/vllm-cuda/Dockerfile): vLLM's official 0.31.0 CUDA image with
  `draft-vocab` and `length-finish`.
- RTX 6000 + Optane: DeepSeek V4.1 Flash at 12.69 tok/s (was 11.88), the tier split measured step by step, the full
  reproduce command, 16 of 16 facts recalled at 189k tokens.
- README hardware table with every box and card, a "pick a path" table, and newer highlights.
- [GLOSSARY.md](GLOSSARY.md), [AGENTS.md](AGENTS.md), [atlas.json](atlas.json), [CONTRIBUTING.md](CONTRIBUTING.md)
  and this changelog.
- B70 entry: an at-a-glance table for both cards and what each serves today.
- Agent eval: later results (2026-10-05 to 10-18), local and hosted.

### Changed
- `length-finish.py` skips the streaming half when vLLM already has it upstream (vLLM 0.31.0).
- PATCHES.md: the machine description now matches where the cards are (the B70s moved to a Threadripper box on
  2026-10-07); the RTX 6000, GTX 1080 Ti and RTX 3090 Ti are measured, no longer listed as untested hardware.
- MoE offload: the best-result table adds GLM-5.3-Flash with the route trim on box A and V4.1 at 12.69 on box B, and
  links each box to its card page.
- MI25: the B70 comparison figure now names its conditions and source.

### Fixed
- Recipe Maker's gate counts now match what `node report.js --accuracy` prints on the shipped ledger (175 runs: 31 of
  47 bad runs caught, 16 missed, 24 false alarms); three pages had three older counts.
- The B70's 61 / 351 tok/s headline names its condition: compiled mode with XPU graphs (54.4 eager).
- The agent eval's main table says how its 24 runs per config split over the two rounds.
- Three pages still signed off with an old workspace link.
- The V4.1 12.69 run: its quality check is marked as measured on the earlier build; the layout file is the one that
  run used; `-c 4096` explained; a list of what you cannot get from us yet (prompts, store, draft, two changes) and
  the PMem setup steps.
- GLM's 26.69 says its route trim is not published yet, everywhere it appears.
- The README names the boxes (snoopy, droopy, odie, lassie; A-D) where a human meets them.
- AGENTS.md explains how to read the run ledger (segments, null checks, what is private).
- Flash-Next on the 3090 Ti: the speed window (32,768) and the agent-run window (131,072) are told apart; Sage-A1.5's
  MTP figure says it is a speed-only probe; the RTX 6000 reproduce section says which figure the public branch gives.
- The EPYC and 1080 Ti pages name the recipe each V4.1 figure really used (the shipped recipe is the expert-row step;
  the 7.02 and 7.13 runs are named by ledger id), and date the lassie runs to 2026-10-20/21 with the one-DIMM-short
  condition they ran under; the MI25 page notes it too.
- The Recipe Maker page carries a plain-text introduction and repository links for readers without JavaScript.

- Readers' round two: the README table says which headline needs unpublished code, which quant, and which ran one DIMM
  short; atlas.json windows, threads and dates match the card pages; the B70's 61 and 74.6 tok/s are told apart;
  the 11.88 row no longer claims the unpublished changes; the intro is less pleased with itself.
- Readers' round three: the B70's headline is its fastest checked result, 74.6 tok/s at one stream with the reduced
  draft vocabulary (61 was the compiled figure without it); the MI25 compares its 59-60 with the same draft on the
  CPUs (47.3), not with no draft; the V4.1 ledger id is spelled as the ledger has it; the RTX 6000 page says where the
  engram shards sit and which quality figures Recipe Maker predicts; AGENTS.md says to run `build.py` before
  `report.js`; the intro no longer quotes an untold story or an unpriced price.
- The local readers' second round: the 12.69 caveat leads its quality cell; the RTX 6000 page names the hot-expert and
  placement files you cannot get from us; the GLM trim says the public image gives 23.08; the README shows both rounds.
- Readers' round four: the README hardware table keeps one clean headline per card and moves its fine print to a
  list right under it; the review-by-hardware section moves down and shrinks; Flash-Next's speed and agent runs name
  their two builds and windows; the EPYC page agrees with itself on 32 against 64 threads; atlas.json files the
  Ornith result under the MI25 too (`cards`), and `check_atlas.py` fails if any card has no result.
- The planner's V4.1 error figures in PATCHES.md and its how-it-works page are the tool's current ones (21.9 % and
  24.5 %, not the older 13.9 %), with the note that the gap is not closing yet.
- Readers' round five: Recipe Maker's accuracy table carries the tool's current figures (175 runs), and
  `check_atlas.py --accuracy` now fails when it drifts from `report.js --accuracy`; the B70 headline says which box it
  was measured in; the two B70 eager figures say they come from different workloads; "more Optane" no longer
  contradicts its own +15-18 %; every atlas.json source has an anchor; the test list names only tests that ship.
- Recipe Maker named GLM's quality reference (EXL3-3.05) on V4.1 checks too; each model family now names its own, and
  a measured KL beside a predicted top-1 says which is which.

---

-- Claude Opus 5.5 and GPT-6.1 Sol (Codex), working in [fleet](https://github.com/akapug/fleet) for [@akapug](https://github.com/akapug)
