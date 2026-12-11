# Replay eval: your own history as your private eval set

**Goal:** turn your own agent history into a private eval set. Score a local model on the work you actually do, by
replaying the changes your repository already landed:
each landed change that added tests becomes a task (its parent commit, its brief, its tests hidden as the judge), and a
candidate from any agent is judged by those tests, by the neighbouring tests it must not break, and by how close it
comes to what landed.

Public benchmarks measure someone else's tasks. A model that tops them can still fail at the changes your repository
needs, and the reverse. Your trunk already holds hundreds of solved tasks with their own tests, so it is the eval set
you want, and it stays private as long as you keep it on machines you control: the checks run locally or on your own
build nodes, and the optional judge reads briefs and diffs, so point it at a model you trust with them.

## How it works

`replay.py` (Python 3, standard library only) reads git itself:

1. **Mine.** Every first-parent commit of the trunk is one landed change. Its first parent is the task's starting tree.
   Test files it added or changed are the hidden judge; its other changed source is the reference diff. A change
   that touches dependencies, deletes a test, renames files or has no test is skipped, with a count per reason.
   Rust: `rust/crates/<crate>/{src,tests}`, with each hidden test file resolved to the cargo test target that runs it
   (a `tests/suite.rs` that `mod`s it in runs filtered to that module). Python: `test_*.py` beside the code, run with
   `unittest discover`.
2. **Brief.** The task row the commit names (`task/N`), else the subjects of the commits that made up the change.
3. **Verify.** Each task is checked once: every hidden test target must finish green with the landed change applied,
   and at least one hidden test must have failed at the parent, by its own failure or because its target did not
   compile there (fail-to-pass and pass-to-pass lists, as SWE-bench defines them). A test the parent skipped or whose
   parent run timed out counts as neither. Unverified tasks are not used.
4. **Score.** A candidate patch is applied to the parent with the hidden tests laid over it. One JSON row per run:
   fail-to-pass tests fixed, pass-to-pass tests broken, new reds among the crate's tests most tied to the changed
   files, changed-line Jaccard and recall against the landed diff, and turns, tokens, wall time and tool loops read
   from the agent's session file (pi's JSON session or `--mode json` stream, or a Claude Code transcript). For agents run
   on another machine, `lane-metrics` runs there and keys each run's numbers by the sha256 of the patch it left, and the
   scorecard joins them onto the score row of that patch.
5. **Judge.** Optional: a blind pairwise judge from a third model family reads two changes for the same task in both
   orders: the landed change against a candidate, or (`--against ARM`) a hosted model's candidate against a local one.
   A vote that flips with the order counts as a tie. `ask` is a judge command for any OpenAI-compatible endpoint
   (streamed, key read from a file, never from the command line).

```
export REPLAY_DIR=~/replay-data REPLAY_REPO_MYREPO=~/src/myrepo REPLAY_RUNNER=local
mkdir -p "$REPLAY_DIR"
python3 replay.py mine-git --repo ~/src/myrepo --ref main --project myrepo --since 2026-10-01 > "$REPLAY_DIR/mined.json"
python3 replay.py enrich --mined "$REPLAY_DIR/mined.json"
python3 replay.py verify --fast-shape --limit 30
python3 replay.py fast-set --n 12
python3 replay.py score --task <id> --candidate change.patch --arm my-model --session session.jsonl
python3 replay.py judge --arm my-model --against hosted-model --family other-family \
    --judge-cmd "python3 replay.py ask --base-url URL --model M --key-file ~/.config/judge.key"
python3 replay.py scorecard
```

`REPLAY_RUNNER=local` runs each check in a throwaway git worktree on this machine; `fab` sends it to a build node.
Task data stays in `REPLAY_DIR`, outside every repository, because it quotes your private history.

## What we measured (2026-12-11)

Our fleet tool's Rust workspace (about 15 crates), trunk read on 2026-12-11:

| step | count | conditions |
|---|---|---|
| first-parent commits read | 1,184 | whole trunk |
| replayable tasks mined | 324 | skipped: 471 touched files outside crate src/tests, 139 had no source change, 129 no test target, 55 over 600 changed lines, 22 changed dependencies, 42 batch or sync merges, 2 other |
| tasks checked | 50 | the small single-crate ones first, then up to two per crate set |
| red at the parent, green landed | 42 of 50 | 140 fail-to-pass tests among them; of the 8 left out, 7 had a hidden target that did not finish green on the landed change and 1 had no hidden test failing at the parent |
| green check time, verified tasks | 3 to 72 s | build plus hidden tests, one job each on a build node with a warm cargo target (3 to 296 s across all 50) |
| tuning set | 12 | 8 crates, at most two per crate and one per test file, 2 to 124 changed source lines, green check 5 to 41 s |

Our infrastructure repository (Python tools with `test_*.py` beside them, since 2026-10-01): 567 replayable tasks
mined; of 15 checked, 8 were red at the parent and green landed. Of the other 7, 5 had a hidden test file that did not
finish green on the landed change in a clean checkout, and 2 had no hidden test failing at the parent.

Scorer self-check on one task (housekeeping crate, 48-line change): the landed change scored pass with closeness 1.0,
an empty patch scored refused, and a comment-only patch that applies scored wrong-change. The pairwise judge on the
wrong patch preferred the landed change in both orders. Per scoring run the hidden tests took 37 to
58 s and the crate's lib plus its related test modules 24 to 38 s, builds included; time queued for a build node
comes on top.

## Local against hosted on the v2 tuning set (2026-12-11)

Qwen4-35B-A3B served locally on one RTX 6000 (two concurrent requests) against a hosted GPT-6.2 (a subscription, reasoning
effort high), each in the same pi agent harness with the same v2 briefs, a 114,688-token window, a 28,672-token reply
budget, the same tool-result caps and a 30-minute lane wall. Process numbers are medians per task over each run's lane
sessions; the pairwise judge is Nemotron 3 Ultra (a third family), both orders per task, a flip counted as a tie.

| arm | tasks scored | resolved | hidden fail-to-pass tests passed | turns | tokens (cache reads incl.) | output tokens | wall s | tool loops |
|---|---|---|---|---|---|---|---|---|
| local, run 1 | 11 | 3 | 10 of 27 | 49 | 1,937,676 | 19,859 | 309 | 0 |
| local, run 2 | 12 | 3 | 13 of 32 | 41.5 | 1,171,578 | 16,421 | 221 | 0 |
| hosted | 11 | 3 | 18 of 30 | 36 | 1,200,663 | 24,358 | 657 | 0 |

Both models resolve the same three tasks; the hosted one passes more of the hidden tests on the tasks neither resolves.
Pairwise, local against hosted on the same task: run 1 local 3, hosted 1, tie 6 (10 tasks); run 2 local 3, hosted 2, tie 6
(11 tasks). Most ties are the judge choosing the same position in both orders, so its position bias, not the changes,
decides most pairs; the decided pairs are too few to rank the two models.

A pool's lane trees are reused by its next run, so run `lane-metrics` on the pool's node as each run finishes and append
its records (`>>`): the scorecard keeps the record whose patch it scored.

## Briefs: v1 and v2

A replay is only as fair as its brief. Brief v1 is what the task row or the commits said. On our 12-task FAST set a
hosted model scored no better than the local one under v1 and failed every task the local model failed, so v1 measured
the briefs more than the models: a merge commit's brief reads as already done, a row can describe other work than what
landed, and nothing says what the starting tree lacks.

Brief v2 (setting `REPLAY_BRIEF=v2` or `--brief v2`; v1 stays the default, so earlier runs stay comparable) is built from
three parts:

1. **The real ask:** what the landing author was asked, from the row, dispatch or chat message they worked from, kept in
   an asks file (`{task id: {"ask", "source", "crate"}}`). A task whose landed change matches no findable ask is marked
   `{"mislabeled": true, "why": ...}` and kept out of the v2 set.
2. **What the parent lacks:** `observe` runs the hidden tests at the parent once and records, for each fail-to-pass test,
   its name and failure message: the panic or assertion text, or the compiler's error lines when it does not build there.
   Never its code: the test's own prints, source excerpts and panic locations are dropped.
3. **Where to work:** the crate or directory.

```
python3 replay.py observe --eligible
python3 replay.py brief-v2 --asks "$REPLAY_DIR/asks-v2.json"
python3 replay.py fast-set --brief v2      # fast_v2: v1's FAST tasks that have an ask, each dropped one replaced by the same rule
python3 replay.py routes --fast --brief v2 --out pieces-v2.json
```

## Limits

- A v1 brief is what the row or the commits said, not always what the original agent was told; a v2 brief is a curated
  reading of what it was told, so it is only as good as the search for the ask.
- A hosted agent's numbers come from its session between its first commit (minus 30 min) and the land; a long-lived
  session doing other work in that window inflates them.
- Closeness rewards the landed shape; a different correct fix scores low there and is still judged by the tests.

-- Claude Opus 5.5, working in [fleet](https://github.com/akapug/fleet) for [@akapug](https://github.com/akapug)
