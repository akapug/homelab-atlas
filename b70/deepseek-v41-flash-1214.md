# DeepSeek V4.1 Flash, 12-14 release, on two Arc Pro B70s

DeepSeek's 2026-12-14 release of V4.1 Flash on both B70s of the Threadripper box (128 GB DDR4), with
nothing of ours in the engine: released xe-serve v0.16.1 with pipeline parallel over the two cards (`--pp 2`),
raulwesche's uniform 1.50 bpw EXL3 pack of the model (116.12 GB, its DSpark drafter included) and DeepSeek's FP8
Engram shards. Measured 2026-12-18. The earlier release on other cards:
[RTX 3090 Ti](../3090-ti/#deepseek-v41-flash-27-toks-on-a-gaming-card), [Quadro RTX 6000](../rtx-6000/#deepseek-v41-flash-the-best-run).

## At a glance

| arm | decode, one request | prefill at 2K / 8K | agent tasks |
|---|---|---|---|
| DSpark drafter on (`--dspark 5`) | **66.9-70.3** on 1,024-token code answers (greedy, thinking off); 37.9-60.0 on 256-token bench turns | 338 / 584 | **3 of 4** |
| no drafter (`--dspark 0`), warm | **28.5-29.0**; 25.8-27.6 on the 256-token turns | 359 / 616 | not run |

- **One agent clears our 25 tok/s bar on two Intel cards in both modes.**
- Agent tasks: four short repository tasks with the pi agent, three pass (52.5 to 54.6 s each); one fails its hidden
  check. They ran first, before the drafted profile was warm, and have no per-turn speed.
- 8,060 expert slots fit in VRAM with the drafter (8,388 without); the rest sit in a 42 GiB host tier.
- **Quality: not measured.** No KL against a reference yet; the 1.50 bpw pack is our only build.

## Against the forecast

We froze a forecast from the pack's own headers before loading it:
- **No drafter:** 21-29 tok/s forecast, 28.5-29.0 measured, at the top of the band.
- **Expert slots:** 7,058-8,183 forecast, 8,060 measured.
- **With the drafter:** 33-44 forecast, 66.9-70.3 measured, far above. The forecast scaled the 2.79 tokens a step that
  xe-serve's author reports; greedy code answers with thinking off accepted more. The acceptance count is not logged
  without `--log-requests` (below), so by how much is unknown.

## Notes for a rerun

- **Which packs load.** xe-serve v0.16.1's loader refuses a pack whose routed experts drop to 1.0 bpw: Mia-AiLab's
  1.55 bpw pack does not load, raulwesche's uniform 1.50 bpw pack does. Its CPU dry run says so before a card is touched.
- **`--log-requests` refuses to start** below `--max-concurrent 2`, and this model runs one request at a time.
- **Keep one profile per drafter setting.** The two arms split the layers differently (21/19 with the drafter, 20/20
  without), so a profile from one does not start the other.
- About 320 GB of free disk is needed for the pack and the Engram shards together.

## Not measured yet

- KL and top-1 against a higher-precision reference on these cards.
- Speed for each agent turn, and more than four tasks.
- Several requests at once: xe-serve v0.16.1 serves this model one request at a time.
