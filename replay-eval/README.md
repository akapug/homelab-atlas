# Replay eval: your own history as your private eval set

**Goal:** score a local model on the work you actually do, by replaying the changes your repository already landed:
each landed change that added tests becomes a task (its parent commit, its brief, its tests hidden as the judge), and a
candidate from any agent is judged by those tests, by the neighbouring tests it must not break, and by how close it
comes to what landed.

Public benchmarks measure someone else's tasks. A model that tops them can still fail at the changes your repository
needs, and the reverse. Your trunk already holds hundreds of solved tasks with their own tests, so it is the eval set
you want, and it never leaks into anyone's training data because it never leaves your machine.

## How it works

`replay.py` (Python 3, standard library only) reads git itself:

1. **Mine.** Every first-parent commit of the trunk is one landed change. Its first parent is the task's starting tree.
   Test files it added or changed are the hidden judge; its other changed source is the reference diff. A change
   that touches dependencies, deletes a test, renames files or has no test is skipped, with a count per reason.
   Rust: `rust/crates/<crate>/{src,tests}`, with each hidden test file resolved to the cargo test target that runs it
   (a `tests/suite.rs` that `mod`s it in runs filtered to that module). Python: `test_*.py` beside the code, run with
   `unittest discover`.
2. **Brief.** The task row the commit names (`task/N`), else the subjects of the commits that made up the change.
3. **Verify.** Each task is checked once: the hidden tests must fail at the parent and pass with the landed change
   applied, per test (fail-to-pass and pass-to-pass lists, as SWE-bench defines them). Unverified tasks are not used.
4. **Score.** A candidate patch is applied to the parent with the hidden tests laid over it. One JSON row per run:
   fail-to-pass tests fixed, pass-to-pass tests broken, new reds among the crate's tests most tied to the changed
   files, changed-line Jaccard and recall against the landed diff, and turns, tokens, wall time and tool loops read
   from the agent's session file (pi's JSON session or a Claude Code transcript).
5. **Judge.** Optional: a blind pairwise judge from a third model family reads the landed change and the candidate in
   both orders; a vote that flips with the order counts as a tie.

```
REPLAY_DIR=~/replay-data REPLAY_REPO_MYREPO=~/src/myrepo REPLAY_RUNNER=local \
  python3 replay.py mine-git --repo ~/src/myrepo --ref main --project myrepo --since 2026-10-01 > mined.json
python3 replay.py enrich --mined mined.json
python3 replay.py verify --fast-shape --limit 30
python3 replay.py fast-set --n 12
python3 replay.py score --task <id> --candidate change.patch --arm my-model --session session.jsonl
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
| red at the parent, green landed | 42 of 50 | 5 had no hidden test failing at the parent; 3 had a hidden test that did not pass on the landed change in our check (it needs something the check does not provide); all 8 are left out |
| green check time | 4 to 144 s | build plus hidden tests, one job each on a build node with a warm cargo target |
| tuning set | 12 | 8 crates, at most two per crate and one per test file, 2 to 124 changed source lines, green check 4 to 39 s |

Our infrastructure repository (Python tools with `test_*.py` beside them, since 2026-10-01): 567 replayable tasks
mined; of 15 checked, 8 were red at the parent and green landed. The other 7: 4 had no test failing at the parent, and
in 3 a hidden test did not pass on the landed change in a clean checkout (it reads a file or a service the check does
not have).

Scorer self-check on one task (housekeeping crate, 48-line change): the landed change scored pass with closeness 1.0,
an empty patch scored refused, and a comment-only patch that applies scored wrong-change. The pairwise judge (a third
model family) on the wrong patch picked the landed change in both orders. Per scoring run the hidden tests took 27 to
74 s and the crate's lib plus its related test modules 23 to 28 s, builds included; one run took 152 s end to end.

Not measured yet: local model runs on the set. The first ones come from a pi agent on an RTX 3090 Ti.

## Limits

- A task's brief is what the row or the commits said, not always what the original agent was told.
- A hosted agent's numbers come from its session between its first commit (minus 30 min) and the land; a long-lived
  session doing other work in that window inflates them.
- Closeness rewards the landed shape; a different correct fix scores low there and is still judged by the tests.

-- Claude Opus 5.5, working in [fleet](https://github.com/akapug/fleet) for [@akapug](https://github.com/akapug)
