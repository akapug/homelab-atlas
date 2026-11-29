#!/usr/bin/env python3
"""The re-read positions parser, against synthetic logs whose answers are known by construction.

Run: python3 -I tests/test_reread_positions.py

Each case is a log this test writes, so the expected numbers are arithmetic on the fixture rather than a
copy of the parser's own logic. The cases that matter are the ones where a wrong answer would look right:
a reuse that is a chunk multiple (a rounding signature) versus one that is not (a different path), and a
best slot that IS the admitted slot (an align question) versus one that is not (an affinity question).
"""
import importlib.util
import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools" / "reread_positions.py"
spec = importlib.util.spec_from_file_location("reread_positions", TOOL)
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)

checks = 0


def check(ok, what):
    global checks
    checks += 1
    if not ok:
        raise AssertionError(what)


def positions(request, prompt, role, slot, held, common, first_diff, end="token_diff"):
    return ("strata serve: reread-prefix positions request=%d prompt_tokens=%d role=%s slot=%d "
            "held_tokens=%d common_tokens=%d first_diff=%d end=%s cached=1 active=0 tainted=0 partial=0 "
            "cvec_match=1" % (request, prompt, role, slot, held, common, first_diff, end))


def reread(reread_n, prompt, reused, source, cause):
    return ("strata serve: re-read %d of %d prompt tokens (reused %d from %s); cause: %s"
            % (reread_n, prompt, reused, source, cause))


def run(text):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
        path = f.name
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = rp.main(["reread_positions.py", path, "--json"])
    check(rc == 0, "the parser exits 0 on a log with re-reads")
    import json
    return json.loads(buf.getvalue())


# 1. A CHUNK-MULTIPLE REUSE IS A ROUNDING SIGNATURE; a non-multiple is a different path.
check(rp.chunk_of(3072) == 3072, "3072 is recognised as the 3072 chunk")
check(rp.chunk_of(6144) == 6144, "6144 is recognised as the 6144 chunk")
check(rp.chunk_of(14586) is None, "14586 is not a chunk multiple")
check(rp.chunk_of(0) is None, "a zero reuse has no chunk")

# 2. THE JOIN: a re-read followed by its two positions lines carries both roles.
rows = run("\n".join([
    reread(21864, 24936, 3072, "another slot's shared prefix", "nothing held goes deeper"),
    positions(42, 24936, "admitted", 3, 24936, 5000, 5000),
    positions(42, 24936, "best_token_match", 7, 24936, 21864, 21864),
]) + "\n")
check(len(rows) == 1, "one re-read is parsed")
r = rows[0]
check(r["reused"] == 3072, "the reused count is read")
check(r["admitted"]["slot"] == 3, "the admitted slot is read")
check(r["best"]["slot"] == 7, "the best slot is read")
check(r["best_common"] == 21864, "the best common is the best slot's common")
check(r["gap"] == 21864 - 3072, "the gap is best_common minus reused")
check(r["same_slot"] is False, "a different best slot is not the admitted slot")
check(r["not_ruled_out"] is True, "a cached, idle, cvec-matching best slot is not ruled out")

# 3. THE SAME SLOT: the gap is still a raw gap, not a proven align cause.
rows = run("\n".join([
    reread(4100, 18686, 14586, "a slot's conversation", "nothing held goes deeper"),
    positions(43, 18686, "admitted", 5, 18686, 16000, 16000),
    positions(43, 18686, "best_token_match", 5, 18686, 16000, 16000),
]) + "\n")
r = rows[0]
check(r["same_slot"] is True, "the same best slot is the admitted slot")
check(r["gap"] == 16000 - 14586, "the gap is the true common minus the reuse")

# 3a. AN ACTIVE SLOT CAN DONATE. shared_prefix.hpp:125-128 is `(active || cached)`, so an active best slot
#     is NOT ruled out - an earlier version of this tool vetoed active and was wrong.
rows = run("\n".join([
    reread(1000, 20000, 3072, "another slot's shared prefix", "nothing held goes deeper"),
    positions(46, 20000, "admitted", 1, 20000, 3072, 3072),
    positions(46, 20000, "best_token_match", 9, 20000, 19000, 19000).replace("active=0", "active=1"),
]) + "\n")
check(rows[0]["not_ruled_out"] is True, "an ACTIVE best slot is not ruled out as a donor")

# 3b. A SLOT THAT IS NEITHER ACTIVE NOR CACHED CANNOT DONATE, so it IS ruled out.
rows = run("\n".join([
    reread(1000, 20000, 3072, "another slot's shared prefix", "nothing held goes deeper"),
    positions(46, 20000, "admitted", 1, 20000, 3072, 3072),
    positions(46, 20000, "best_token_match", 9, 20000, 19000, 19000).replace("cached=1", "cached=0"),
]) + "\n")
check(rows[0]["not_ruled_out"] is False, "a slot neither active nor cached is ruled out")
check(rows[0]["gap"] == 19000 - 3072, "the gap is still reported, with the rule-out as the explanation")

# 3c. TAINTED AND CVEC-MISMATCHED ARE RULED OUT.
for flag, label in (("tainted", "a tainted best slot"), ("cvec", "a cvec-mismatched best slot")):
    line = positions(46, 20000, "best_token_match", 9, 20000, 19000, 19000)
    line = line.replace("tainted=0", "tainted=1") if flag == "tainted" else line.replace("cvec_match=1", "cvec_match=0")
    rows = run("\n".join([
        reread(1000, 20000, 3072, "another slot's shared prefix", "nothing held goes deeper"),
        positions(46, 20000, "admitted", 1, 20000, 3072, 3072),
        line,
    ]) + "\n")
    check(rows[0]["not_ruled_out"] is False, "%s is ruled out as a donor" % label)

# 3d. A MEASURED ZERO GAP IS A MEASUREMENT, not None. The best slot held exactly what was reused.
rows = run("\n".join([
    reread(100, 5000, 3000, "a slot's conversation", "nothing held goes deeper"),
    positions(48, 5000, "admitted", 1, 5000, 3000, 3000),
    positions(48, 5000, "best_token_match", 1, 5000, 3000, 3000),
]) + "\n")
check(rows[0]["gap"] == 0, "a best common equal to the reuse is a measured zero, not None")

# 3e. A PAIR THAT DISAGREES ON REQUEST ID OR PROMPT SIZE IS NOT A PAIR.
for bad in (positions(99, 24936, "best_token_match", 7, 24936, 21864, 21864),      # wrong request id
            positions(42, 99999, "best_token_match", 7, 99999, 21864, 21864)):     # wrong prompt size
    rows = run("\n".join([
        reread(21864, 24936, 3072, "another slot's shared prefix", "nothing held goes deeper"),
        positions(42, 24936, "admitted", 3, 24936, 5000, 5000),
        bad,
    ]) + "\n")
    check(rows[0]["pair_mismatch"] is True, "a disagreeing pair is flagged")
    check(rows[0]["best"] is None, "a disagreeing pair is not joined")
    check(rows[0]["gap"] is None, "a disagreeing pair yields no gap")

# 4. A RE-READ WITH NO POSITIONS LINE IS UNMEASURED, never zero.
rows = run(reread(3258, 3258, 0, "nothing", "nothing held starts this prompt") + "\n")
r = rows[0]
check(r["best"] is None, "no positions line leaves best unset")
check(r["best_common"] is None, "no positions line leaves best_common unset")
check(r["gap"] is None, "no positions line leaves the gap unmeasured, not zero")

# 5. A BEST SLOT THAT HELD EXACTLY WHAT WE USED IS A MEASURED ZERO, not an unmeasured None. (This is the
#    same case as 3d, kept here as the contrast with 4: no pair is None, a matched pair with no shortfall is 0.)
rows = run("\n".join([
    reread(100, 5000, 3000, "a slot's conversation", "nothing held goes deeper"),
    positions(44, 5000, "admitted", 1, 5000, 3000, 3000),
    positions(44, 5000, "best_token_match", 1, 5000, 3000, 3000),
]) + "\n")
check(rows[0]["gap"] == 0, "a best common equal to the reuse is a measured zero")

# 6. THE END STATE IS CARRIED, so a prefix-end is not read as a mismatch.
rows = run("\n".join([
    reread(50, 4000, 2000, "a slot's conversation", "nothing held goes deeper"),
    positions(45, 4000, "admitted", 2, 2000, 2000, -1, end="held_end"),
    positions(45, 4000, "best_token_match", 2, 2000, 2000, -1, end="held_end"),
]) + "\n")
check(rows[0]["admitted"]["end"] == "held_end", "the end state is carried")
check(rows[0]["admitted"]["first_diff"] == -1, "a prefix end has no differing token")

# 7. A MALFORMED POSITIONS LINE IS SKIPPED, not half-parsed.
rows = run("\n".join([
    reread(10, 3000, 0, "nothing", "nothing held starts this prompt"),
    "strata serve: reread-prefix positions request=1 prompt_tokens=3000 role=admitted slot=0",
]) + "\n")
check(rows[0]["admitted"] is None, "a truncated positions line is not parsed")

print("reread positions: %d checks passed" % checks)
