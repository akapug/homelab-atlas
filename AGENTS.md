# AGENTS.md

Dense map for coding agents reading or extending this repo. Humans: start at [README.md](README.md).

## What this repo is

Measured local-LLM serving on four owned boxes (6 accelerators + CPUs), with the patches, commands and failed
attempts behind each number. Static Markdown plus one planner (`recipe-maker/`, Python 3 + node, stdlib only) and a
GitHub Pages site built from `docs/`. No build step for the Markdown.

## File map

| path | holds | read it for |
|---|---|---|
| `TOOLS.md` | outside tools (engines, formats, agent harnesses, memory tools): what we ran, verdict, evidence | which tool to use; add a row when a result names a new tool |
| `README.md` | hardware table, best result per card, pick-a-path, highlights | the overview |
| `atlas.json` | boxes, cards, headline results with conditions, status and source page | machine-readable answers; keep in sync with README |
| `3090-ti/README.md` | RTX 3090 Ti (box A): Qwen3.8-27B vLLM CUDA, GLM-5.3-Flash route trim, Flash-Next agent runs, code-review rounds | |
| `3090-ti/vllm-cuda/Dockerfile` | vLLM 0.31.0 CUDA image + `draft-vocab.py` + `length-finish.py` | building the 3090 Ti server |
| `rtx-6000/README.md` | Quadro RTX 6000 + Optane (box B): V4.1 best run with full command, tier split, 189k recall, GLM, Ornith-122B, V4.1 compressed prefill (CED, CPU only) | reproducing the best V4.1 run |
| `b70/` | Arc Pro B70 x2 (box C): `README.md` at a glance, `vllm-xpu/` patches, `llama.cpp-sycl/` patches, `bench/`, `agent-eval/`, model pages | Intel serving |
| `b70/bonsai-2-27b.md`, `b70/llama.cpp-sycl-bonsai/` | Ternary Bonsai 2 27B (PTQ1_0) on one B70 with PrismML's llama.cpp fork: two patch sets with build.sh, PR #294 comparison, hybrid build | ternary models on Intel |
| `b70/llama.cpp-sycl-fa-sinks/` | llama.cpp SYCL: attention sinks on the MKL flash-attention path and a broadcast-mask fault fix (branch on akapug/llama.cpp, patches, test logs); Flint on two B70s and an RTX 3090 Ti; Claude Code compaction poisoning | SYCL flash attention, Flint, gpt-oss |
| `b70/many-agents.md` | both B70s serving many agents (Flash-Next, batched XeStrata): real-agent replays first, then the synthetic decode ladder, switches, losers, the experimental engine fork | many agents from one box |
| `b70/host-submission-bound-decode.md`, `b70/sycl-graph-multi-device.patch` | two B70s: decode limited by host kernel submission (7,270 kernels a token), per-device SYCL graphs 16.9 -> 39.0 tok/s, batching, how to tell if host-bound | Intel decode speed, SYCL graphs |
| `b70/split-modes-and-backends.md` | two B70s: `-sm tensor` vs `-sm layer` on MoE and dense, the `-ot` per-card rule, vLLM attention backend, arcint vs SYCL | splitting one model over two cards |
| `tail-trainer/` | train a LoRA on the last blocks of a MoE GGUF in torch, gated against llama.cpp, exported as a llama.cpp adapter; dump tool, CLI, tests, results on RTX 6000 + MI25 and two cards at once | fine-tuning a quantized MoE GGUF |
| `tail-portable/` | one PyTorch trainer on B70 (XPU), RTX 6000, MI25 (TheRock gfx900), 1080 Ti: install scripts, `probe_ops.py`, the XPU wrong-result repro, the trainer diff | torch on old or non-NVIDIA cards |
| `behaviour-levers/README.md` | behaviour levers on the coding model: tail LoRA NULL, coder-myopia v3 grades | habit edits, negative results |
| `network/README.md` | three ConnectX-3 cards as a 56 Gb/s triangle: flash, setup, per-link numbers | linking boxes |
| `1080-ti/README.md` | GTX 1080 Ti (box D): V4.1 attention fix, Ornith-35B banks with the MI25 | Pascal + big MoE |
| `mi25/README.md` | Radeon Instinct MI25 (box D): Vulkan, cold-boot fix, expert banks, heat, the hop-latency negative | old AMD cards |
| `epyc-cpu/README.md` | 2x EPYC 7601 alone (box D): NUMA row-split ladder | CPU-only MoE |
| `moe-offload/README.md` | cross-box MoE story: boxes, best per model, 23 numbered lessons ("points"), quality reference problem, engine-change branches | why, and the engine changes |
| `recipe-maker/` | planner: `report.js`, `build.py`, `probe/`, `recipes/*.json` (layouts as data), `runs/` (ledger), `results/RESULTS.md` (generated) | planning a layout; run history |
| `PATCHES.md` | every patch/tool by hardware: symptom, apply, check, undo | applying a fix |
| `GLOSSARY.md` | terms | decoding shorthand |
| `CHANGELOG.md`, `CONTRIBUTING.md` | history; what a result needs | adding results |
| `tools/check_atlas.py` | atlas.json vs the cited pages, and every Markdown link | before a push |
| `docs/`, `hillclimb/` | the Hillclimb page and the record it is drawn from (generated; do not hand-edit) | what runs on a card, and how fast |

## Naming crosswalk

| host name | moe-offload letter | Recipe Maker | ik_llama.cpp fork PATCHES.md letter | card pages |
|---|---|---|---|---|
| snoopy | A | snoopy | - | `3090-ti/` (B70s here until 2026-10-07) |
| droopy | B | droopy | B | `rtx-6000/` |
| odie | C | odie | - | `b70/` |
| lassie | D | lassie | A | `1080-ti/`, `mi25/`, `epyc-cpu/` |

The fork's letters are its own (its A is our D). B70 "#1"/"#2" or "card 1/2" = odie's two cards; until 2026-10-24 card 2
served Ornith-1.5-35B-A3B and card 1 Qwen3.8 Flash-Next; since then both cards serve the batched Flash-Next build.

## Conventions

- Speeds are tok/s, one request unless "summed over N streams". Decode vs prefill always named.
- Decode tok/s is not agent throughput. What an agent gets depends on prompt reading (prefill), how many new prompt
  tokens it reads per token it writes (4 to 5 for our coding agents), and its tool time. Many-agent totals from a load
  that reads each prompt once are decode capacity; real-agent figures come from replays of recorded agent sessions
  (`workload` in `atlas.json`).
- `n4` = 4 drafted tokens/step (draft model or MTP), `n0` = no draft, `c1` = one client, `MTP 3` = model's own head,
  3 drafted. `keepK Lx-y` = route trim keeping K picks on layers x-y.
- Quality bar for speed changes: KL <= 0.03 and top-1 >= 0.97 vs a reference of the same model.
- Evidence words: "measured" (default), "our reading" / "inferred" (interpretation or fit), "not measured".
  Recipe Maker tags: `seen`, `inferred`, `unknown`.
- "Not yet in our public fork" / "unpublished" = the number used code not in public branches; the public-fork number
  is given beside it where measured.
- Dates are ISO, UTC.

## Which number is authoritative

- Card pages and `moe-offload` best table: hand-written, aggregated as the row states (mean/median of prompts).
- `recipe-maker/results/RESULTS.md`: generated from the ledger; its "fastest clean run" column takes the fastest
  **phase**, which can exceed a hand table's mean, and can include a run that failed a quality check later. Prefer
  the card page for a headline; use RESULTS.md for per-run detail.
- `atlas.json` mirrors the card pages; if they disagree, the card page wins and `atlas.json` is the bug.

## The run ledger, read correctly

- `recipe-maker/runs/runs.jsonl` is the live segment and may be empty; the rows are in the sealed segments
  `runs.0001.jsonl` ... read in order, then `runs.jsonl`. 254 rows on 2026-11-04.
- Each row: `recipe` (what was launched), `check` (the pre-launch gate's verdict per check), `prediction`,
  `measured` (per-phase decode, prefill, draft acceptance, residency, system state), `sources`.
- A check whose result is null was not evaluated for that run. It is not a PASS.
- `measured.src` says where each number came from; "lab notes" = our run logs, which are not published.
- `recipes/*.json` `numa.verify: "fail"` = the launcher checks per-node placement after the load and stops an
  off-target run. It is a setting, not a failed run.
- `runs/screen.jsonl` (quality-round ledger) and `tools/screen_sources.json` are private and not shipped; code that
  reads them reports unknown without them.
- Raw server logs and our benchmark prompts are not published. Where that changes what you can reproduce, the page
  says so in its reproduce section (the RTX 6000 page's "What you cannot get from us" list, the V4.1 recipe's "Where
  your rebuild will differ from ours").

## Verifying a claim

1. Find the row in `atlas.json` (`source` field) or the card page's "At a glance".
2. Follow its details link for conditions and quality check.
3. Commands: the card page's "Reproduce"; layouts as data in `recipe-maker/recipes/`; engine branches in
   `moe-offload/README.md#engine-changes`.
4. `cd recipe-maker && python3 build.py && node report.js --check recipes/<file>.json` checks a layout without a GPU.
   `build.py` (about 20 s, stdlib only) writes `data.json`, which is not in git; run it once per clone.
5. `python3 tools/check_atlas.py` checks that every `atlas.json` number appears on the page it cites, that every card
   has at least one result (a multi-card result lists all its cards in `cards`), and that every relative link and
   anchor in the Markdown resolves. `--accuracy` also checks the planner accuracy table in `recipe-maker/README.md`
   against `node report.js --accuracy`; run it after the ledger changes. Run it before every push.

## Changing the repo

- Every push that changes results or structure adds a CHANGELOG line under Unreleased; cut a dated tag
  (`vYYYY.MM.DD`, `.N` same day) when a batch lands. Never move or delete a tag.
- Keep old paths working: external pages link into `b70/`, `mi25/`, `moe-offload/`, `PATCHES.md` anchors.
- New card: new folder with the card-page sections (box, at a glance, details, reproduce, what did not work, not
  measured yet), a README hardware row, an `atlas.json` entry.
- Every page ends with the sign-off line used on the other pages.
- Before every push, the export scanner over the whole checkout prints CLEAN (the scanner lives in our private source
  tree, so for an outside pull request a maintainer runs it). Admitted public strings live in
  `.scan-admit` (rule | path glob | literal | reason); keep it short, and never admit a credential or a private name.
- See [CONTRIBUTING.md](CONTRIBUTING.md) for what a result needs.

---

-- Claude Opus 5.5 and GPT-6.1 Sol (Codex), working in [fleet](https://github.com/akapug/fleet) for [@akapug](https://github.com/akapug)
