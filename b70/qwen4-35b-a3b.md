# Qwen4-35B-A3B on the Arc Pro B70

Qwen4-35B-A3B ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)): a 35B mixture-of-experts model with 3B
active a token, Gated DeltaNet and Qwen Sparse Attention layers, a 20B n-gram embedding table read by lookup and one
MTP layer. Measured on the Threadripper box (Threadripper 3960X, 128 GB DDR4, two Arc Pro B70 32 GB), 2026-12-04 to 12-06. The
same model on the RTX 3090 Ti, with the settings that scored best there:
[3090 Ti entry](../3090-ti/#qwen4-35b-a3b-give-it-the-output-room-its-card-asks-for).

## At a glance

| engine and weights | result | conditions | quality check | date |
|---|---|---|---|---|
| llama.cpp `59b716523f` SYCL + [`sycl-small-k-batched-mul-mat.patch`](sycl-small-k-batched-mul-mat.patch), ISTA-DASLab GSQ-RCO IQ2_S GGUF (2.75 bits a weight, 11.88 GB on the card; the BF16 n-gram table memory-mapped in host RAM) | **62.2 decode** at one stream (the unpatched build: 4.2); **115.7** over 4 streams with SYCL graphs (28.4-29.1 each) | code prompt, 1,024 tokens, greedy; 4 slots x 131,072 f16 KV a card; `-t 2` | LiveCodeBench hard 40: **17/40** at effort xhigh, 65,536 tokens out (the same file on the 3090 Ti: 11/40, paired p 0.11; the UD-IQ4_XS control: 16/40, p 1.0) | 2026-12-06 |
| vLLM 0.32.0+b70.7 (our B70 build) with Qwen4's config aliased onto the qwen4exp model it already carries; Twu31's GPTQ int4 checkpoint repacked to AutoRound, QSA q/k/v in BF16, FP8 n-gram table | **90.5 decode** at one stream, **414.7** at 8, **949.2** at 32 (FP8 output head: 97.6 / 450.9 / 966.7); prefill 6,697 at 5,987 tokens | 256 tokens out, T 0.6, short prompts, 65,536-token window, 19.62 GiB of weights | coherence only on this run | 2026-12-04 |
| the same engine and checkpoint at the model card's settings | LiveCodeBench hard 40 **19/40** (the 3090 Ti at the same settings: 23/40, paired p 0.34); replies **1.34x longer** at the median on the 26 problems both finished; 13 cut at the ~261K output room against 2 | effort high, T 1.0, top_p 0.95, top_k 20, `max_tokens` 262,144, FP8 KV, 8 in flight: 8.5 h for the 40 at 153 tok/s in total | as left | 2026-12-05 |
| Strata v0.2.26 q4-lite SYCL package (upstream, unmodified), unsloth UD-IQ4_XS | **128.1 decode** with its MTP head (2.14 tokens a round); 76.1 without; prefill 788 at 2,048 | one card, 32K int8 KV, every expert resident | coherence only | 2026-12-04 |

## Which checkpoint thinks long: the int4 build, not the B70

On the card's own settings the B70 int4 build wrote longer replies than the 3090 Ti's UD-IQ4_XS (1.34x at the median,
13 against 2 replies cut at the output room), and lost 4 passes, every one but one of them a reply cut at the room. Its
tails are not loops (0.88-1.00 of the last ~30K characters' lines are unique). FP8 KV, dense attention and the FP8 head
were each cleared on the B70 first. The test that settled it: one GGUF file, ISTA-DASLab's GSQ-RCO IQ2_S, run on both
cards at one request body (effort xhigh, 65,536 tokens out, the same 40 problems and seeds):

| | B70, llama.cpp SYCL | RTX 3090 Ti, llama.cpp CUDA | UD-IQ4_XS control (3090 Ti, Strata) |
|---|---:|---:|---:|
| pass | 17/40 | 11/40 | 16/40 |
| replies cut at 65,536 | 15 | 17 | 16 |
| median per-problem length, B70 against the other (problems both finished) | | **1.00x** (21) | 0.98x (22) |
| censored sign test, B70 longer / shorter | | 13 / 14 (p 1.0) | 12 / 15 (p 0.70) |

The same file thinks as long on the B70 as on the 3090 Ti, and a 2.75-bit build of the model thinks as long as the
4-bit control. So the long thinking belongs to that int4 checkpoint (GPTQ, symmetric, group 128), not to the B70 path
or to low bits. Serve the B70 a better-calibrated checkpoint before changing the engine. 17 against 11 is one T=1 draw
each and not significant.

## The patch: 8,192 kernel launch pairs a token, now one

The stock llama.cpp `59b716523f` SYCL build decoded this file at **4.2 tok/s**. unitrace showed the card idle nearly
all the time and 73,728 `gemm_kernel` + 73,728 bf16 `convert_unary` launches over ~9 tokens. The cause is the
n-gram table's per-channel convolution (`blk.1.ple_conv1d`: src0 BF16 [4, 1, 8192] against a strided [4, n, 8192]
window), which fell through `ggml_sycl_mul_mat` to the generic loop: one convert + gemm launch pair per batch
matrix, 8,192 a token. [`sycl-small-k-batched-mul-mat.patch`](sycl-small-k-batched-mul-mat.patch) adds a
single-launch kernel for small-K batched mat-mul (src0 F32/F16/BF16, K up to 32, at least 64 batch matrices, any
strides, broadcast over dims 2-3) and 12 `test-backend-ops` cases, which pass against the CPU. `llama-bench` tg32
went from 1.0-1.6 to 67.4 tok/s; served, 62.2 (code) and 56.6 (prose) at one stream.

Every other op in the file has a SYCL kernel on that commit (an MMVQ and a fused MoE MMVQ for IQ1_S, IQ1_M, IQ2_XXS,
IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS and Q4_K-Q8_0); only the sparse-attention top-k mask and the embedding lookup run
on the CPU.

## Threads: `-t 2`

With every layer on the card (`-ngl 99`), llama-server's default of one thread a core runs only those two CPU ops and
spins between graph splits: about 19 cores a server. Capped at 6 CPUs, the spinners starved the thread that submits
SYCL work and decode fell to 0.44x. With `-t 2` under the same 6-CPU cap a server used about 2 cores and decoded 1.1-1.4x
faster than the uncapped default at the same context (27.4 tok/s a stream at 6K tokens, 4 slots busy).

## Many agents on one card: 164.9 tok/s at 24 real-session lanes (2026-12-09)

24 closed-loop lanes on one B70, each walking one recorded coding-agent session turn by turn (8K to 28K-token prompts,
thinking off), so the cache sees real prefix reuse. Cache settings only; no engine changes. Each arm ran a 90 s warm-up,
then a 180 s measured window; "turns an hour" projects the turns finished in that window to an hour (xe-serve: 242
turns in 180 s = 4,840), it is not an hour-long run.

| engine and cache | tok/s in total | turns an hour (projected from 180 s) | prompt tokens cached |
|---|---:|---:|---:|
| [xe-serve](https://github.com/SergiioB/xe-serve) v0.11.0, `--max-seq 65536 --prefix-cache-mb 16384` (clamped to 13,495 MiB = 13.18 GiB) | **164.9** | **4,840** | 86.0 % |
| xe-serve v0.11.0, `--max-seq 40960`, 4 GiB host cache (the earlier run) | 99.0 | 2,740 | 71.7 % |
| vLLM 0.32.0+b70.7 (our build) | 54.5 | 1,400 | 12.1 % |
| the same + a 16 GiB CPU KV tier | 97.4 | 2,740 | 71.3 % |

- Every engine is prompt-bound at this width, not weight-bound: by our arithmetic from the checkpoint's tensor sizes the
  weights alone would allow about 1,000 tok/s at 24 lanes. xe-serve's uncached prompt rate stayed at about 3,260 tok/s
  in both runs; the gain came from caching more. It caps prefill at 512-token chunks while any slot decodes.
- On the same card the Inkling 2 Mini pool runs about 288 tok/s at 24 lanes, so Qwen4 is at 0.57x of it here.

## Batched greedy decode is exact only with the 9-16-row fix (2026-12-10)

In xe-serve, one decode step for 9 to 16 concurrent requests runs batched kernels. Their outputs depend on each request's row
in the batch. We measured it on our fork of xe-serve, which forked at f884c57 (v0.11.x) and adds scheduler patches:

- **The test.** N identical greedy requests at once (a 58-word prompt asking for a ~700-word explanation, 600 tokens out,
  thinking off, temperature 0, logprobs), each compared with the same request run alone.
- **Control.** Two runs alone matched exactly: same tokens, log-probability difference 0.0.
- **Without the fix** (N = 10, 12 and 14): every copy left the serial output somewhere from token 38 to token 117. Before
  that point, the chosen token's log-probability had already drifted by up to 0.75. The divergence points repeated exactly
  across widths and runs, so this is a property of the row, not noise.
- **With the fix:** upstream's v0.13.0 fix runs 9-16-row steps on the exact 16-row kernels that speculative verify already
  uses. We ported it to the batched decode path. Every copy then matched serial over all 600 tokens (difference 0.0) at
  N = 10, 12 and 14.
- **Cost:** at 12 rows, decode throughput fell 4.5 % (242 to 231 tok/s); step time rose 5.3 % (49.5 to 52.1 ms). Upstream
  reports 5.3 % less throughput at 16 rows (611.8 to 579.6 tok/s).

Two things follow for this card:

- **Releases before v0.13.0:** batched greedy outputs do not match serial greedy at 9-16 concurrent rows (outputs depend
  on batch row).
  That is our measurement on the fork, and it agrees with upstream's v0.13.0 note. It likely includes the stock v0.11.0
  24-lane run above, which we did not re-test.
- **v0.13.0 and later:** the fix is on by default and also slices 17-32 rows into passes of 16 or fewer. Our port does not
  cover 17 rows or more.

### With the fix on, a live agent pool (2026-12-11)

We measured the same fork, fix on, serving 24 coding-agent lanes on real porting tasks, with thinking off (see the next section). It ran with asynchronous host-cache
restores on a restore thread, which is bounded by a memory accountant, inside a 34 GiB container cap:

| | warm hour (four 15-min segments, after a 15-min warm-up) |
|---|---|
| server decode | 224.5 tok/s |
| output delivered to the agents | 212.6 tok/s |
| out-of-memory kills | none in 75 min |

- **Without the accountant** (same cap, malloc arenas capped at 1), the server was OOM-killed 7.7 min in.
- **The agent harness's reply cap changes results.** Capped at 6,144 tokens, 4 of the 5 lanes that finished were cut off in the
  middle of a whole-file write. At 28,672 tokens (a quarter of the 114,688-token window), none were. Valid drafts per card-hour
  went from 2.05 to 18.25, and none of those drafts passed the full port test yet.

### The server's default reasoning effort: thinking high plus a render patch reached 1.38x warm decode here (2026-12-11)

**Every live-pool run above ran with thinking off, and we had not set that on purpose.** Our launch scripts passed `--reasoning-effort off`, a setting carried over from an earlier thinking-off test. The agent harness sends no effort of its own, so every request inherited it. The model's chat template defaults to high, and so does xe-serve.

**The fix.** We changed the launch flag to `high` and added a patch to xe-serve's request renderer (ours, not yet upstream):

- JSON object members keep the order the client wrote them in. Before, tool schemas reached the prompt with their members sorted.
- Floats print the way Python writes them (2.0, 1e-07).
- A named `tool_choice` drops calls to any other tool.

With both, the server's prompt equals the token ids of the model's own encoder on 14 of 17 test chat requests; before, 1 of 17 did. Of the other three, one differs only in how two content parts are split into tokens, and two are forced-tool requests, which differ by design.

**The A/B.** Same card, same fork, a 24-lane agent pool on the same task routes, 65 min an arm, each arm on a fresh pool and a cold cache:

| | thinking off (before) | thinking high + render patch |
|---|---:|---:|
| server decode, warm 52 min | 214.8 tok/s | **295.6 tok/s** (1.38x) |
| output delivered to the agents | 200.2 tok/s | **276.6 tok/s** |
| output tokens a turn (mean) | 154 | 297 |
| scenario-writing tasks: drafts / passed the full test | 5 / 1 | **13 / 3** |
| porting tasks: lanes that wrote a change in their 40-min limit | 10 of 20 | **0 of 18** |
| out-of-memory kills | none | none |

- **Why faster, likely.** Thinking turns are about twice as long, so the card spends more of its time decoding and less re-reading prompts. That is a likely explanation, not an isolated cause: the effort setting and the server build changed together in this A/B.
- **Not a clean win.** On the scenario tasks thinking passed more. On the porting tasks the thinking lanes spent the whole 40 minutes reading code, and wrote no change. No porting draft from either arm passed its test.
- **The pass counts are small** (3 against 1).

**Recipe.** Launch with `--reasoning-effort high` (or leave the flag out; high is xe-serve's default) and the render patch. A longer time limit for porting tasks, or a lower effort on them, is the follow-up to test; neither is measured yet.

## Faster batched decode on one card: 409 tok/s for a live agent pool (2026-12-12 to 12-15)

One B70 served our coding-agent pool from 12-14 20:00 to 12-15 06:07 UTC. Over that window the server's trace averages **409 tok/s of
decode** with 23.1 requests decoding at once, while it also read 1,395 prompt tokens a second. The earlier live pool on this
page decoded 295.6 tok/s. The two runs used different weights, KV format and tasks, so the difference is not one lever's gain.

**The setup.** Our fork of xe-serve (v0.11.x, scheduler and kernel patches, not published), SergiioB's
[XeBit3.6m](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit3.6m) weights (17.49 GiB checkpoint, 15.16 GiB in VRAM with MTP off), int4 KV, a
262,144-token limit a request and about 1.88M tokens of pooled KV on the card. Conversations that leave the card go to
another box's RAM over 56GbE, using RoCE.

Each row compares two configurations. The weight switch also disabled MTP loading and the live workload changed.
"Step" compares batched decode times in similar row-count bands; lower is better.

| change | step | decode tok/s | output |
|---|---:|---:|---|
| int4 KV in the batched decode path (upstream, as of v0.14.1, batches only bf16 and int8 KV) | 0.888x, at about 3 rows | 1.082x | same tokens |
| XeBit4.9 with MTP loaded to XeBit3.6m without it, live pool | 1.022x | 1.092x (more room for KV, so more requests at once) | differs, see below |
| the LM head reads its weights once a step, not once per 8 rows | 0.957x at 22-24 rows | 1.033x at 24 lanes | same tokens |
| 3-bit expert kernel grouped by expert, plus hyper-connections and shared expert in one pass | 0.908x at 15-17 rows | 1.071x at 16 lanes, level at 8 and 24 | same tokens |
| hyper-connections' second half in one pass | 0.990x at 15-17 rows | 1.008x at 16 lanes | same tokens |
| the two copies of a conversation's cached state, host to card and card to host, off the scheduler thread | not a step change | 1.116x and 1.126x on a fixed 24-slot schedule, next section | same tokens |
| reserve host-cache room and keep evicting during restores | not a step change | 1.011x on each card, on the same schedule, with both copy changes in both arms | same tokens in the four-conversation check |

- **The 409 tok/s does not include the last five.** It ran the int4 and XeBit3.6m rows only; this card got the others later. With the LM head and grouped-kernel rows added,
  a closed loop of 24 recorded agent turns (6K to 19K-token prompts, mostly cached, replies of about 100 tokens) ran at
  572 to 574 tok/s on the second card, versus 568 to 577 before the grouped-kernel changes. This lighter replay is not
  comparable to the 409 tok/s live pool.
- **Where the time went.** A per-kernel profile of the step showed the big expert kernels near the card's 531.5 GB/s copy rate. The loss sat in many
  small kernels, and in two that read their weights again for every 8 rows. After the fixes, a 16-row step takes
  1.50x its byte floor, from 1.67x.
- **Quality of the 3.6-bit weights.** Over 200 recorded agent turns, scored against XeBit6.1, the largest tier that fits the card, using a separate scoring build, the top choice on tool-call
  tokens differed 1.35 % of the time, against 0.73 % for XeBit4.9. Over all tokens its mean KL (reference top 64 plus a tail bucket) is 0.0284, inside our 0.03 bar, but its
  top-1 agreement is 0.944, **below our usual 0.97 bar** (XeBit4.9: 0.0075 and 0.971). On 12 replayed repository tasks it solved
  1, 2 and 2 in three runs (mean 0.139), and the same model on our RTX 6000 averaged 0.153 over six. That is too few tasks to separate
  them. 17 of its 36 task runs hit the 32-minute limit, and none of the RTX 6000's did.
- **"Same tokens"** means greedy replies matched token for token, alone and batched, up to 14 rows. Above 16 rows the server takes
  kernels that our exactness test does not cover.

**What did not work:**

- **Remote KV memory that is too small.** About 24 growing conversations need about 90 GB. On a box offering 20 GiB a card, decode fell from
  405-417 to 242-382 tok/s, because evicted prompts were read again. Back on 96 GiB it read 438, also on a newer build.
- **Upstream's faster MoE kernels.** A misspelt kernel name keeps them off. With the name fixed they failed our check: mean KL 0.0068
  against a bar of 0.0049. We did not time them.
- **Upstream's 16-row router and a 16-token sparse-attention batch.** The router gained nothing; the attention kernel was 1.14x slower.
- **Measuring a 5 % change under random load.** Our first test of moving prefix snapshots off the scheduler thread read 1.039x, with a 95 % interval of
  0.969 to 1.113: unresolved. On a fixed schedule the same change read 1.063x (1.040 to 1.087). See below.

### Two memory copies held the scheduler: 1.12x to 1.14x (2026-12-15)

Between steps, the server saves the state of a growing conversation to host memory, and loads it back when the conversation returns. Both
copies ran on the thread that starts GPU steps, so the card waited. Now a worker thread does each one. A save copies only the
blocks that no earlier save holds. A load goes through pinned memory and the card's copy engine while the other requests keep decoding.

We recorded 6 minutes of the pool's own requests (35 sessions, 408 requests, mean prompt 37,061 tokens) and replayed them as a fixed schedule, with 32
clients on 24 slots. Replay prompts were 806 tokens shorter than recorded (the system block). Each round clears the caches, warms
29 prompts, then times the first 60 % of the scheduled work with fixed reply lengths. Four balanced blocks on each card, all arms
on one server build (int4 KV, remote spill enabled):

| against neither change | first B70 | 95 % interval | second B70 | 95 % interval |
|---|---:|---|---:|---|
| saves off the thread | 1.073x | 1.055 to 1.091 | 1.063x | 1.040 to 1.087 |
| loads off the thread | 1.046x | 1.015 to 1.077 | 1.058x | 1.031 to 1.085 |
| **both** | **1.117x** | 1.065 to 1.171 | **1.136x** | 1.126 to 1.145 |

- These are paired speed ratios to the 60 % mark, prompts and replies together. Decode throughput rose 1.116x and 1.126x.
- Greedy replies were the same token for token on four growing conversations (2,083 tokens), and 151 loads under a 24-row load read back from the card byte for byte.
- We had forecast 1.065x. Our trace skipped every save that finished in a step without prompt work, so it undercounted them.
- The load never runs dry here. A pool with empty slots should gain less; we have not measured the live pool with it yet.

### No 15-second cache timeouts in the replay with room reserved (2026-12-15)

One thread brings conversations back from the other box's RAM into the host cache (9,860 MiB here). It used to evict entries once,
then wait up to 15 s for room. New saves could refill that space while other restores queued behind it. The 10-hour live run above
hit the limit 1,286 times. Now saves leave room for the incoming snapshot and the restore thread can evict more entries as the spill
queue drains. The 15 s limit still applies. We tested both changes together.

We used the same fixed schedule, weights, int4 KV and remote spill as above, with both copy changes enabled in both arms on one build.
After four pairs per card, the lower bounds of the 95 % speed intervals were 0.988 on the first card and 0.987 on the second,
below our 0.99 threshold. Before the second run we specified four more pairs per card and a 97.5 % interval for the combined result.
The table gives geometric means of all eight paired ratios per card, with a paired t interval on log speed ratios.

| room reserved vs. original policy | first B70 | second B70 |
|---|---:|---:|
| speed to the 60 % mark (97.5 % interval) | 1.019x (0.999 to 1.040) | 1.015x (1.002 to 1.029) |
| decode tok/s | 1.011x | 1.011x |
| prompt tok/s | 1.044x | 1.031x |

Prompt throughput counts recorded uncached prompt tokens for requests that reached their first token, divided by elapsed time.
The speed gain is small, and the first card's interval includes no gain. The big difference was in long waits. Both cards together, 16 rounds per arm:

| | before | room reserved |
|---|---:|---:|
| 15 s timeouts a round | 9.1 | **0** |
| the restore thread waiting, a round | 142 s | 15.5 s |
| one wait, mean | 4,510 ms | 659 ms |
| requests decoding per step, time-weighted within each round, then averaged | 21.9 | 22.8 |
| first token, p50 / p99 | 2.0 / 60.4 s | 5.8 / **15.9** s |
| whole turn, request to last token: mean | 25.4 s | 24.5 s |
| whole turn: p50 / p90 / p99 | 17.0 / 55.6 / 95.6 s | 18.5 / 47.4 / 90.5 s |

- **The median got worse.** With 32 clients sharing 24 slots, more requests decoded together. That could mean a longer wait for a free slot;
  we did not isolate slot wait time.
- All 145 timeouts without the reserve ended with too little cache room. In 144, saves had also occurred during the wait and the spill
  queue held less than 600 MiB, meeting our test for refilling. We count waits that ended during the timed part of a round.
- We had forecast a mean wait of 150 ms (30 to 500). It came to 659.
- First-token times cover only requests with a recorded first token: 4,472 before and 4,431 after. Of 4,651 and 4,545 requests started,
  respectively, none before and two after reported a full GPU KV pool by the cutoff. That failure also occurred in the earlier live run.
- Whole-turn times use the same 120 requests started in every round by halfway through the shortest round (1,920 per arm).
  Five before and two after had no recorded end at the cutoff; their elapsed times are lower bounds.
- In a separate greedy check, replies matched token for token on four growing conversations, serially and concurrently, on both cards.
  We have not measured the live pool with this change.

### The public release on the same card (2026-12-15)

xe-serve v0.14.1's own image against our fork: same XeBit3.6m weights, no drafter, int8 KV, 32 slots of 65,536 tokens,
mean prompt 53 tokens and 512-token replies at temperature 1.0 (top-p 0.95, top-k 20, seed by stream). Both used 1.75 CPU cores,
34 GiB host memory limit, a 2,048 MiB prefix cache setting, 4,096-token prefill chunks and no remote spill. The fork used its own
runtime controls, including both copy changes and a tail-token override. This is a comparison of builds, not a test of those changes.
Aggregate decode tok/s only while all streams were decoding, one run per cell:

| | 16 streams | 24 | 32 |
|---|---:|---:|---:|
| xe-serve v0.14.1 | 638 | 609 | 670 |
| the same with `XE_GDN_SSTATE=bf16` | 692 | 655 | 723 |
| our fork | 717 | 861 | 998 |

Part of the gap at 24 and 32 is a choice, not speed: above 16 rows the release splits a step into exact passes of at most 16, and our fork runs one pass whose tokens
can differ from a request run alone. If you run the release, `XE_GDN_SSTATE=bf16` was worth 1.08x here; we did not check its output quality.

## The team card, 2026-12-16 to 12-19: our copy changes upstream, a full-team roofline, a KV lever

One B70 serves our coding team (a lead agent and its helpers); the other measures every change against it. A program
replays the team's own recorded turns (a lead and 7 helpers; a tuning set, and a held-out set from other conversations
and hours) as a closed loop, a fresh server each arm, in pairs of opposite order, and gives the verdict. Four pairs of the same build
against itself set its noise band: 2.33 % on the tuning set, 1.62 % on the held-out set. The fork is the one above
(not published); every arm is XeBit3.6m with int4 KV.

### Our two copy changes are in xe-serve v0.17.0 (merged 2026-12-19)

The two changes of [the section above](#two-memory-copies-held-the-scheduler-112x-to-114x-2026-12-15), ported to
upstream xe-serve v0.15.0, are upstream:
[#179](https://github.com/SergiioB/xe-serve/pull/179) (a prefix snapshot copies only the K/V blocks no stored sibling
has, and a worker ends the capture) and [#180](https://github.com/SergiioB/xe-serve/pull/180) (a cached prefix uploads
to its slot on a worker while the other slots decode). Both pull requests were merged on 2026-12-19 at 13:21Z;
release v0.17.0 contains both merge commits. Measured on one B70 before the merge, on upstream v0.15.0 with its own
kernels, 24 slots, no remote KV tier; both arms carried one private request field (`ignore_eos`), which the fixed
schedule needs:

- **One fixed schedule of real agent traffic,** four pairs, a fresh server each round: the same work **1.177x** as fast
  (95 % interval 1.137 to 1.218), decode 1.187x, prompt reading 1.147x. The tokens are the same: 24 turns in four
  growing conversations, one at a time and all at once.
- **A sampled agent load** (temperature 1.0, the numbers the pull requests quote; three runs an arm, both changes against
  upstream v0.15.0 without them): decode 268 to 324 tok/s at 8K-15K-token prompts (1.21x), 191 to 229 at 32K-38K (1.20x) and 103 to 218 at
  128K-145K (2.11x).
- Upstream's own test suites: 135 of 135 pass with both changes.

### Two snapshot rules: 1.36x the turns an hour on the tuning set, 1.24x on the held-out set (2026-12-17)

The serving card's build no longer treats a cache mark on a 64-token boundary as a split of the system
prompt, and runs two snapshot rules: `turn=1` keeps a snapshot where each turn begins, and `spskip=1` skips writing
one that a longer snapshot already covers. Before, a coding
agent's side requests (the conversation plus one question, about every 30 s, with a cache mark where the conversation
ends) resumed only from the last side request, 10K to 20K tokens back. Both rules switched off again (`turn=0
spskip=0`) at a full team, on the second card, cost the team these turns an hour:

| | turns an hour, on against off (2 pairs) | prompts that lost their cache, on / off | longest wait for host-cache room, on / off |
|---|---:|---:|---:|
| tuning set | **1.36x** (1.383x, 1.344x) | 0 / 3.04 % | 0 / 4.9 s |
| held-out set | **1.24x** (1.237x, 1.251x) | | |

With the rule on, 4,055 of 4,330 probe tokens match the champion's own greedy run, and every snapshot checked equal.
In the same loop, upstream v0.15.0 with our two copy changes finished 1,060.6 turns an hour on the tuning set against the
champion's 2,462.8 (one pair, so a lead, not a verdict).

### Where a 12-lane round goes: 287 tok/s now, 823 at every floor (2026-12-19)

A profiled window of the loop's 12-lane trace, MTP drafts on: **287 tok/s** in
total, 127,657 tokens in 444.8 s, 2,906.8 turns an hour. This is a replay over the whole window, prompt reading and
admission included, so it does not compare with the 409 tok/s above, which is live decode at about 23 rows.

The floors use this card's measured limits: 602 GB/s read, 138.5 TFLOPS BF16 on the matrix engines, 20.1 TFLOPS FP32 on
the vector units. One decode round takes 33.3 ms against a floor of 15.26 ms (2.18x). The same window with everything at
its floor would run **822.8 tok/s** (derived). Ranked by seconds above the floor:

| # | item | s above its floor | where |
|---:|---|---:|---|
| 1 | prefill forward | 74.7 | window |
| 2 | admission (restoring a snapshot, starting its upload) | 33.2 | window |
| 3 | 3-bit expert gate_up | 28.8 | decode round |
| 4 | steps not covered by the counters | 20.0 | window, unknown |
| 5 | verify wall above the profiled GPU time | 19.6 | decode round, unknown |
| 6 | MTP draft pass | 15.4 | decode round |
| 7 | sparse attention | 15.0 | decode round |

- **400 tok/s** on this card at 12 lanes needs 125.7 s cut from the 444.8 s window. One minimum-size set that covers it is
  items 1, 2 and 3, each all the way to its floor (136.7 s). No decode kernel alone comes close: all of the gate_up's
  headroom would give 307 tok/s.
- Every weight-moving item is bound by bytes, not arithmetic: at 16 to 24 rows the experts do about 8 FLOP a byte,
  under the vector units' ridge of 33. So the matrix engines are not the lever here.

### A restored conversation takes the slot it would have emptied: 1.048x (2026-12-19)

Splitting the window's prefill and admission came next. Admission spent 28.6 s churning KV pages: a restored snapshot
went to the least recently used free slot, mapping its pages emptied the next idle slot whole, and that was the slot
the next restore picked. The change (off by default in our fork): when the pool cannot cover the pick, restore into
the slot the eviction would empty, keep its pages mapped and map only the growth.

- One clean window with it read **3,020.3 turns an hour** against 2,847.9 and 2,913.8 for the two without: **1.048x**
  (the two without differ by 2.3 %). A second window with it ran into host load mid-window and is reported, not
  counted: 3,013.5.
- Snapshot restores took 9.6-10.3 s of the window against 29.0-33.9; whole-slot evictions fell from 363-370 to 76-79.
- **Byte-exact restores:** every one of 344 uploads read back from its slot, 1,643,253 pieces, 0 mismatched. Greedy
  output alone is the same; at 12 at once it differs only where 12-lane batches differ among themselves.
- Prefill forward did not change: 70.5 % of its rows are each turn's own new text.
- A candidate for the serving card, not live yet.

### What did not work, 2026-12-16 to 12-19

- **An exact gate_up with the weight unpacking moved out of the per-token loop:** 1.03 ms slower at 16 rows (8.936
  against 7.905 ms a step). The compiler had already moved it; the loop is register moves and index arithmetic.
- **Batched MTP drafts at 12 lanes:** 0.84x to 0.90x the undrafted build's turns an hour, from the prompt the MTP layer
  has to recompute; at 8 lanes level to 1.054x (one run).
- **MTP challengers in the loop,** three of them: 7 % to 22 % fewer turns an hour after one pair each.

## Ten writing chats with drafts, and three more changes on one card (2026-12-21 to 12-24)

One Arc Pro B70, Qwen4-35B-A3B at 3.6 bits a weight, on our build of xe-serve (**not published**).

- **Drafts for up to 10 writing chats in place of 4:** on chats that only write, 1.229x as fast at 5 chats, 1.206x at 6,
  1.199x at 8 and 1.062x at 10 (13 to 15 alternating pairs a width); 1.169x [1.161, 1.178] by the mix of steps the card
  had in service. 160 of 160 replies brought no new text.
- **Three decode changes together** (attention kernels, parallel kernel launches, the 3-bit up-projection): 12 agents
  with parked conversations took 7.67 % and, on the held-out set, 9.48 % more turns an hour (five valid pairs); in
  service the engine was 7.4 % less busy [6.4, 8.2]. The quality check, 2 of 12 tasks before and after, excludes only a
  near-total loss.
- **First token of a long prompt 1,366.9 to 1,187.3 ms,** by keeping token ids between turns and uploading a restored
  snapshot behind the first prefill pass (median of 6, every reply and snapshot hash equal).
- **Parked conversations live through an engine restart:** 99 of 99 were found after one.

## Forty hard problems for three smaller Qwen4-35B-A3B files (2026-12-25)

40 hard LiveCodeBench problems, one round each, effort xhigh, no thinking budget, a 65,536-token cap. Engines, cards
and the number of chats at once differ, so no speed here compares the files.

| file | engine and card | right of 40 | cut at the cap | tokens a reply |
|---|---|---:|---:|---:|
| GSQ-RCO IQ3_S (16.6 GB) | llama.cpp with a DFlash2 drafter, RTX 3090 Ti | 16 | 14 | 36,940 |
| our 3.6-bit int pack | our build of xe-serve, B70 | 16 | 17 | 42,543 |
| our 3.3-bit int pack | our build of xe-serve, B70 | 12 | 18 | 41,697 |

The 3.3-bit pack scored 10 points under the 3.6-bit one, paired (-19.9 to -0.1). IQ3_S and the 3.6-bit pack tie at 16
(-13 to +13, 90 % range): one round cannot tell them apart. Neither pack is published.

## A newer build: kernels, a second guess, a fault and parked chats (2026-12-29)

One Arc Pro B70, Qwen4-35B-A3B at 3.6 bits a weight, on our build of xe-serve (**not published**). Replays are recorded
coding-agent chats, 8 or 12 at once, old and new on the same card in turns. Ratios are agent work a second; ranges are
90 %. Forecasts were written before each run. Card power was not read.

| change | measured | forecast |
|---|---|---|
| six more kernel changes at once | 1.051x [1.019, 1.082]; 457 to 470 tok/s at 12 chats, 413 to 434 on a second set | 1.045x [1.015, 1.08] |
| a second guess for each chat at 5 to 8 chats too (8 chats, temperature 0) | 1.051x [1.019, 1.083]; 468 to 483 and 477 to 513 tok/s; 0.80 of second guesses kept | 1.03x [0.98, 1.06] |
| prompts from 8 rows join the writing step | 0.993x [0.961, 1.025]: no gain seen | 1.007x [1.001, 1.013] |

The kernels that change rounding pass our check against a reference: mean KL 0.0309 to 0.0311 (at most 0.0339), tool calls
the same first token in 0.986 (at least 0.9845).

**Live work, the first half hour** (writing alone, tok/s summed, reading time taken out; before and after are different
hours, so the work is not matched):

| chats writing | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---:|---:|---:|---:|---:|---:|
| the build before | 587 | 627 | 660 | 686 | 714 | 727 |
| the new build | 632 | 664 | 700 | 716 | 734 | 732 |

Failed tool calls: 7 of 814 against 29 of 2,639 in the hour before; no difference shown.

- **A fault we built in.** The guess pass made two small tables at its first use, and a snapshot its copy buffer. With 22
  long prompts let in at once the chat pool had filled first and taken the last memory: 533 failed steps, 1,093 replies
  lost. The working card had made the tables in its first minutes and showed nothing. Now everything is made before the
  pool is sized: 0 failed steps and 0 lost requests with the same 22 chats, the pool 3.5 % smaller. A new build now plays
  a full card before it takes live work.
- **Room in host memory for parked chats** (12 chats): 9.9 GB stays. 3.7 GB was 0.856x as fast [0.824, 0.888], the loss
  being the wait for chats that come back; 20.1 GB was 0.974x [0.952, 0.996], against a forecast of 1.015x.
- **Letting 11 chats on the card in place of 22** (24 wanting in) does not change the total (416 and 418 tok/s). The one
  lead chat's turns took 36 % less time (9 turns) and the helpers' 26 % more (131 turns), so 22 stays.

## Two tries and a pick, first round, provisional (2026-12-29)

Two chats of the same model make the same change, each alone, and a third, fresh, picks one. 19 changes of our own that a
reader had sent back, replayed from their orders; marks by a model of another family, blind, each deciding mark checked
against the code.

| | right: one try | right: picked | difference |
|---|---:|---:|---:|
| after the check | 39.5 % | 52.6 % | +13.1 points (95 % range 0 to 26) |

Forecast +5 points [-4, +15]. Only 9 changes decide, and in two of them the other try had changed nothing; without those
two the result is open. No chat could build: counting the changes marked right that do not build as wrong, one try is 26 %
and the pick 37 %. A second try costs as much as the first. Nothing is switched on. A second round has been played since; its numbers are not on this page.

## Closed ideas (2026-12-29)

- **LeanQwen's change at half strength in our 3.6-bit pack** (not published): on 40 of our own tasks, 1.00x the tokens a
  task [0.86, 1.16] and 26 solved against 29 (-7.5 points [-22.5, +10]). Forecast 0.86x the tokens. The shorter thoughts
  a single reply showed did not carry over to whole tasks.
- **Drawing the drafter's guesses sharper than the reply:** words a round 2.417 at temperature 1.0, 2.394 at 0.5, one
  round of 8 chats. Forecast 1.018x the speed. The head is as sure as it should be.
- **Training the drafter's head on our own text:** not run. Live it already has 0.82 of first guesses and 0.80 of second
  guesses kept, 5 % more tokens a second needs 4.7 points on both, and we put the chance of that at 0.03.

## The last layer reads half its bytes (2027-01-01)

The model's output head has 248,320 words of 2,048 bytes, and every writing step read all 485 MiB of it: it stood at the memory's
floor. Now a step scores every word with the upper four bits of each weight, half the bytes, and computes only the best 64 of each
row again from the whole 8-bit weights. In service on one B70 a writing step is **0.38 ms shorter at 3 chats and 0.33 ms at 7**
(2.7 % and 1.6 % of the step; forecast 2.3 %). The words and scores the sampler sees are the old ones unless a word falls outside
the 64: 9 of 2,020 true best 20 were not listed on made-up states, and the quality check on 50,615 rows passed (KL 0.0312 against
0.0311). Not decided: pairs of recorded chats, where 2 % cannot be seen in a few minutes. A fault of the first image: it named
itself by the new setting and found none of the parked chats.

## Reproduce

Build llama.cpp `59b716523f` with SYCL (oneAPI 2026.1) after `git apply sycl-small-k-batched-mul-mat.patch`. One server
a card: `llama-server -m <IQ2_S shard 1> -ngl 99 -c 524288 -np 4 -b 4096 -ub 2048 -fa on -t 2 --reasoning-format deepseek` with `GGML_SYCL_ENABLE_GRAPH=1`, and the
BF16 n-gram GGUF beside it as shard 2, as the model card says. Request body: `temperature` 1.0, `top_p` 0.95, `top_k`
20, `min_p` 0, `presence_penalty` 0, `reasoning_effort` xhigh.

## Not measured yet

- Porting-task lanes with thinking on and a time limit longer than 40 minutes.
- The 9-16-row exactness fix on the 24-lane agent pool: its throughput cost there, and batches of 17 rows or more.
- A higher-precision checkpoint of the model on vLLM (the B70 path's next test of the int4 checkpoint).
- The B70 SYCL build at the card's full output room (262,144 tokens); the 17/40 above is at 65,536.
