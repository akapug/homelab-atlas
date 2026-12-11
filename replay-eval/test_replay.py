#!/usr/bin/env python3
"""replay.py: the miner's classification and target resolution, the cargo and session parsers, the pool screen
protocol. No fab, no network: a throwaway git repo stands in for gen5."""
import importlib.util
import hashlib
import io
import json
import re
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location("replay_under_test", HERE / "replay.py")
r = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(r)
ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def git(repo, *a):
    return subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", *a], env=ENV, check=True,
                          capture_output=True, text=True).stdout


def write(root, path, text):
    p = Path(root) / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


class FabOffPath(unittest.TestCase):
    def test_fab_in_local_bin_is_found_when_path_lacks_it(self):
        with tempfile.TemporaryDirectory() as home:
            fab = Path(home) / ".local" / "bin" / "fab"
            fab.parent.mkdir(parents=True)
            fab.write_text("#!/bin/sh\n")
            fab.chmod(0o755)
            with mock.patch.dict(os.environ, {"PATH": "/nonexistent", "HOME": home}):
                self.assertEqual(r.fab_bin(), str(fab))
            with mock.patch.dict(os.environ, {"PATH": "/nonexistent", "HOME": home + "/none"}):
                self.assertIsNone(r.fab_bin())


class Gen5Repo(unittest.TestCase):
    """A two-commit gen5-shaped repo: a crate whose tests/suite.rs mods the rest in (autotests = false)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="replay-test-")
        self.addCleanup(self.tmp.cleanup)
        self.repo = self.tmp.name
        git(self.repo, "init", "-q", "-b", "main")
        write(self.repo, "rust/crates/fleetd-x/Cargo.toml", '[package]\nname = "fleetd-x"\nautotests = false\n\n'
              '[[test]]\nname = "suite"\npath = "tests/suite.rs"\n\n[[test]]\nname = "alone"\n')
        write(self.repo, "rust/crates/fleetd-x/src/lib.rs", "pub fn f() -> u32 { 1 }\n")
        write(self.repo, "rust/crates/fleetd-x/src/door.rs", "pub fn door() {}\n")
        write(self.repo, "rust/crates/fleetd-x/tests/suite.rs", "mod old_one;\n")
        write(self.repo, "rust/crates/fleetd-x/tests/old_one.rs", "use fleetd_x::door;\n#[test] fn t() { door::door() }\n")
        write(self.repo, "rust/crates/fleetd-x/tests/alone.rs", "#[test] fn a() {}\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "base")
        self.parent = git(self.repo, "rev-parse", "HEAD").strip()
        write(self.repo, "rust/crates/fleetd-x/src/door.rs", "pub fn door() {}\npub fn knock() -> u32 { 2 }\n")
        write(self.repo, "rust/crates/fleetd-x/tests/suite.rs", "mod old_one;\nmod new_one;\n")
        write(self.repo, "rust/crates/fleetd-x/tests/new_one.rs", "#[test] fn k() { assert_eq!(fleetd_x::door::knock(), 2) }\n")
        write(self.repo, "ledger/rows.jsonl", "{}\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "fix(x): knock answers 2\n\nrow task/77\n\nFleet-Seat: some-seat\nFleet-Session: sess-1")
        self.landed = git(self.repo, "rev-parse", "HEAD").strip()

    def mine(self):
        out = io.StringIO()
        with redirect_stdout(out):
            r.main(["mine-git", "--repo", self.repo, "--ref", "HEAD", "--project", "gen5", "--runner", "cargo"])
        return json.loads(out.getvalue())

    def test_a_landed_lane_becomes_a_task_with_hidden_tests_and_its_hosted_session(self):
        doc = self.mine()
        self.assertEqual(len(doc["tasks"]), 1, doc["exclusions"])
        t = doc["tasks"][0]
        self.assertEqual((t["parent"], t["landed"]), (self.parent, self.landed))
        self.assertEqual(t["prod_files"], ["rust/crates/fleetd-x/src/door.rs"])
        self.assertEqual(t["ignored_files"], ["ledger/rows.jsonl"])
        self.assertEqual(sorted(t["hidden_files"]), ["rust/crates/fleetd-x/tests/new_one.rs", "rust/crates/fleetd-x/tests/suite.rs"])
        self.assertEqual(t["rows"], ["task/77"])
        self.assertEqual(t["hosted"]["sessions"], [{"seat": "some-seat", "session": "sess-1"}])
        self.assertTrue(t["fast_shape"])

    def test_a_modded_in_unit_runs_through_its_target_filtered_and_the_mod_line_does_not_run_the_whole_suite(self):
        t = self.mine()["tasks"][0]
        self.assertEqual(t["targets"], [{"crate": "fleetd-x", "target": "suite", "filters": ["new_one::"], "units": ["new_one"]}])

    def test_focused_names_the_units_that_mention_the_changed_module_and_the_lib(self):
        t = self.mine()["tasks"][0]
        f = t["focused"][0]
        self.assertEqual(f["units"], ["old_one"])
        self.assertEqual([x["target"] for x in f["targets"]], ["lib", "suite"])
        self.assertEqual(f["targets"][1]["filters"], ["old_one::"])

    def test_a_named_test_target_runs_whole(self):
        self.assertEqual(r.resolve_units(self.repo, self.landed, "fleetd-x", ["alone"]),
                         [{"crate": "fleetd-x", "target": "alone", "filters": [], "units": ["alone"]}])

    def test_a_dependency_change_is_not_a_task(self):
        c = {"files": {"rust/Cargo.lock": (1, 1), "rust/crates/a/src/x.rs": (1, 0), "rust/crates/a/tests/t.rs": (2, 0)},
             "created": set(), "deleted": set()}
        self.assertEqual(r.classify_cargo(c), (None, "dependency-change"))


class LocalRunner(unittest.TestCase):
    """mine-git, verify and score end to end on a unittest repo with the local runner (no fab)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="replay-local-")
        self.addCleanup(self.tmp.cleanup)
        self.repo = os.path.join(self.tmp.name, "repo")
        os.makedirs(self.repo)
        git(self.repo, "init", "-q", "-b", "main")
        write(self.repo, "tool/calc.py", "def double(x):\n    return x + x\n")
        write(self.repo, "tool/test_calc.py", "import unittest\nimport calc\n\nclass T(unittest.TestCase):\n"
              "    def test_double(self):\n        self.assertEqual(calc.double(2), 4)\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "base")
        write(self.repo, "tool/calc.py", "def double(x):\n    return x + x\n\n\ndef triple(x):\n    return 3 * x\n")
        write(self.repo, "tool/test_calc.py", "import unittest\nimport calc\n\nclass T(unittest.TestCase):\n"
              "    def test_double(self):\n        self.assertEqual(calc.double(2), 4)\n\n"
              "    def test_triple(self):\n        self.assertEqual(calc.triple(2), 6)\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "feat(calc): triple")
        self.data = os.path.join(self.tmp.name, "data")
        patches = [mock.patch.object(r, "RUNNER", "local"), mock.patch.object(r, "DATA", self.data),
                   mock.patch.object(r, "RESULTS", os.path.join(self.data, "results")),
                   mock.patch.dict(os.environ, {"REPLAY_REPO_DEMO": self.repo})]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        out = io.StringIO()
        with redirect_stdout(out):
            r.main(["mine-git", "--repo", self.repo, "--ref", "HEAD", "--project", "demo"])
        mined = os.path.join(self.tmp.name, "mined.json")
        Path(mined).write_text(out.getvalue())
        self.tasks = os.path.join(self.data, "tasks.json")
        with redirect_stdout(io.StringIO()), mock.patch.object(r, "load_rows", lambda: {}), \
                mock.patch.object(r, "load_sessions", lambda: {}):
            r.main(["enrich", "--mined", mined, "--out", self.tasks])

    def test_verify_finds_the_new_test_red_at_the_parent_and_green_landed(self):
        with redirect_stdout(io.StringIO()):
            r.main(["verify", "--tasks", self.tasks, "--par", "1"])
        t = json.loads(Path(self.tasks).read_text())["tasks"][0]
        self.assertTrue(t["verify"]["ok"], t["verify"])
        self.assertEqual(t["verify"]["F2P"], ["tool/test_calc.py::test_calc.T.test_triple"])
        self.assertEqual(t["verify"]["P2P"], ["tool/test_calc.py::test_calc.T.test_double"])

    def test_score_tells_the_landed_change_from_a_wrong_one(self):
        with redirect_stdout(io.StringIO()):
            r.main(["verify", "--tasks", self.tasks, "--par", "1"])
        tid = json.loads(Path(self.tasks).read_text())["tasks"][0]["id"]
        wrong = os.path.join(self.tmp.name, "wrong.patch")
        Path(wrong).write_text("diff --git a/tool/calc.py b/tool/calc.py\n--- a/tool/calc.py\n+++ b/tool/calc.py\n"
                               "@@ -1,2 +1,3 @@\n def double(x):\n     return x + x\n+# no triple here\n")
        rows = {}
        for arm, cand in (("landed", "landed"), ("wrong", wrong)):
            out = io.StringIO()
            with redirect_stdout(out):
                r.main(["score", "--tasks", self.tasks, "--task", tid, "--candidate", cand, "--arm", arm])
            rows[arm] = json.loads(out.getvalue())
        self.assertEqual((rows["landed"]["verdict"], rows["landed"]["closeness"]["line_jaccard"]), ("pass", 1.0))
        self.assertEqual(rows["wrong"]["verdict"], "wrong-change")

    def test_brief_v2_quotes_the_ask_and_the_parents_failure_never_the_tests_code_and_v1_stays(self):
        with redirect_stdout(io.StringIO()):
            r.main(["verify", "--tasks", self.tasks, "--par", "1"])
            r.main(["observe", "--tasks", self.tasks, "--par", "1"])
        t = json.loads(Path(self.tasks).read_text())["tasks"][0]
        v1_prompt = t["prompt"]
        self.assertTrue(t["observed"]["ok"], t["observed"])
        self.assertEqual([f["test"] for f in t["observed"]["failures"]], ["test_calc.T.test_triple"])
        self.assertIn("AttributeError", t["observed"]["failures"][0]["message"])
        asks = os.path.join(self.tmp.name, "asks.json")
        Path(asks).write_text(json.dumps({t["id"]: {"ask": "Callers need calc to triple a number.", "source": "row task/1",
                                                    "crate": "tool"}}))
        with redirect_stdout(io.StringIO()):
            r.main(["brief-v2", "--tasks", self.tasks, "--asks", asks])
        t = json.loads(Path(self.tasks).read_text())["tasks"][0]
        b = t["brief_v2"]
        self.assertTrue(b.startswith("Callers need calc to triple a number."))
        self.assertIn("test_calc.T.test_triple", b)
        self.assertIn("has no attribute 'triple'", b)
        self.assertIn("Work in: tool.", b)
        self.assertNotIn("assertEqual", b)                   # the hidden test's code stays hidden
        self.assertNotIn("3 * x", b)                         # and so does the fix
        self.assertEqual(t["prompt"], v1_prompt)             # v1 is untouched
        self.assertEqual(r.task_prompt(t, "v1"), v1_prompt)
        self.assertTrue(r.task_prompt(t, "v2").startswith(b))


class Parsers(unittest.TestCase):
    def test_closeness_drops_rust_comments(self):
        landed = "diff --git a/src/a.rs b/src/a.rs\n--- a/src/a.rs\n+++ b/src/a.rs\n@@ -1 +1,2 @@\n+let x = 1;\n+// why\n"
        agent = "diff --git a/src/a.rs b/src/a.rs\n--- a/src/a.rs\n+++ b/src/a.rs\n@@ -1 +1 @@\n+let x = 1;\n"
        self.assertEqual(r.closeness(agent, landed)["line_jaccard"], 1.0)

    def test_cargo_output_in_one_stream(self):
        out = """   Compiling fleetd-x v0.1.0
     Running tests/suite.rs (target/debug/deps/suite-abc)

running 2 tests
test new_one::k ... ok
test new_one::m ... FAILED

test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 9 filtered out
"""
        got = r.parse_cargo(out, ["suite", "lib"])
        self.assertEqual(got["suite"]["status"], "fail")
        self.assertEqual(got["suite"]["failed"], ["new_one::m"])
        self.assertEqual(got["lib"]["status"], "error")      # no Running line: did not build or run

    def test_a_compile_error_is_red(self):
        out = "error[E0425]: cannot find function knock\nerror: could not compile fleetd-x (test \"suite\")\n"
        self.assertEqual(r.parse_cargo(out, ["suite"])["suite"]["status"], "build-fail")

    def test_a_named_target_at_any_path_is_the_invoked_one_and_a_timeout_is_no_verdict(self):
        out = "     Running tests/suite_c/main.rs (target/debug/deps/suite_c-1)\ntest a::b ... ok\n\ntest result: ok. 1 passed; 0 failed\n"
        self.assertEqual(r.parse_cargo(out, ["suite_c"], rc=0)["suite_c"]["status"], "pass")
        self.assertEqual(r.parse_cargo(out, ["suite_c"], rc=101)["suite_c"]["status"], "error")
        self.assertEqual(r.parse_cargo("   Compiling x\nREPLAY: timed out", ["t"])["t"]["status"], "timeout")

    def test_only_observed_failures_are_fail_to_pass(self):
        green = {"c::t": {"status": "pass", "tests": {"a": "ok", "b": "ok", "c": "ok", "d": "ok"}}}
        red = {"c::t": {"status": "fail", "tests": {"a": "FAILED", "b": "ok", "c": "ignored"}}}
        self.assertEqual(r.test_split(red, green), (["c::t::a"], ["c::t::b"]))
        self.assertEqual(r.test_split({"c::t": {"status": "build-fail", "tests": {}}}, green)[0],
                         ["c::t::a", "c::t::b", "c::t::c", "c::t::d"])
        self.assertEqual(r.test_split({"c::t": {"status": "timeout", "tests": {}}}, green), ([], []))

    def test_unittest_subtest_failure_and_expected_failure(self):
        out = ("test_a (m.T.test_a) ... ok\ntest_b (m.T.test_b) ... expected failure\n\n"
               "======================================================================\n"
               "FAIL: test_a (m.T.test_a) (i=2)\n----\nRan 2 tests in 0.0s\n\nFAILED (failures=1)\n")
        got = r.parse_unittest(out)
        self.assertEqual(got["tests"], {"m.T.test_a": "FAILED", "m.T.test_b": "ok"})

    def test_a_ruN_pool_patch_compares_in_repository_paths(self):
        landed = "diff --git a/rust/crates/x/src/a.rs b/rust/crates/x/src/a.rs\n--- a/rust/crates/x/src/a.rs\n+++ b/rust/crates/x/src/a.rs\n@@ -1 +1 @@\n-old\n+new\n"
        pool = ("diff -ruN base/crates/x/src/a.rs w/crates/x/src/a.rs\n--- base/crates/x/src/a.rs\t2026\n+++ w/crates/x/src/a.rs\t2026\n"
                "@@ -1 +1 @@\n-old\n+new\n")
        got = r.closeness(pool, landed, agent_paths=r.patch_paths(["-p1", "--directory=rust"]))
        self.assertEqual((got["files_common"], got["line_jaccard"]), (1, 1.0))

    def test_an_infrastructure_error_is_not_a_build_failure(self):
        self.assertEqual(r.parse_cargo("error: No space left on device (os error 28)\n", ["t"])["t"]["status"], "error")
        out = "error[E0432]: unresolved import `x`\nerror: could not compile `c` (test \"t\") due to 1 previous error\n"
        self.assertEqual(r.parse_cargo(out, ["t"])["t"]["status"], "build-fail")
        killed = ("error: could not compile `c` (lib)\n\nCaused by:\n  process didn't exit successfully: `rustc ...` "
                  "(signal: 9, SIGKILL: kill)\n")
        self.assertEqual(r.parse_cargo(killed, ["t"])["t"]["status"], "error")

    def test_a_new_failure_inside_an_already_red_target_is_new_red(self):
        base = {"c::lib": {"status": "fail", "tests": {"a": "FAILED", "b": "ok", "c": "ok"}}}
        foc = {"c::lib": {"status": "fail", "tests": {"a": "FAILED", "b": "ok", "c": "FAILED"}}}
        self.assertEqual((r.green_tests(base) - r.green_tests(foc)) | (r.failed_tests(foc) - r.failed_tests(base)), {"c::lib::c"})

    def test_a_git_patch_applied_under_a_directory_compares_in_repository_paths(self):
        landed = "diff --git a/rust/crates/x/src/a.rs b/rust/crates/x/src/a.rs\n--- a/rust/crates/x/src/a.rs\n+++ b/rust/crates/x/src/a.rs\n@@ -1 +1 @@\n-old\n+new\n"
        pool = "diff --git a/crates/x/src/a.rs b/crates/x/src/a.rs\n--- a/crates/x/src/a.rs\n+++ b/crates/x/src/a.rs\n@@ -1 +1 @@\n-old\n+new\n"
        got = r.closeness(pool, landed, agent_paths=r.patch_paths(["-p1", "--directory=rust"]))
        self.assertEqual((got["files_common"], got["line_jaccard"]), (1, 1.0))
        self.assertEqual(r.closeness(landed, landed)["line_jaccard"], 1.0)

    def test_an_abstain_is_not_a_vote_for_a(self):
        self.assertEqual(re.search(r"VOTE (ABSTAIN|TIE|A|B)\b", "VOTE ABSTAIN").group(1), "ABSTAIN")

    def test_only_files_keeps_the_kept_sections(self):
        patch = ("diff --git a/src/a.rs b/src/a.rs\n--- a/src/a.rs\n+++ b/src/a.rs\n@@ -1 +1 @@\n-x\n+y\n"
                 "diff --git a/tests/t.rs b/tests/t.rs\n--- a/tests/t.rs\n+++ b/tests/t.rs\n@@ -1 +1 @@\n-p\n+q\n")
        kept = r.only_files(patch, lambda p: not p.startswith("tests/"))
        self.assertIn("src/a.rs", kept)
        self.assertNotIn("tests/t.rs", kept)


class BriefV2(unittest.TestCase):
    CARGO = """     Running tests/suite.rs (target/debug/deps/suite-1)

running 2 tests
test new_one::k ... ok
test new_one::m ... FAILED

failures:

---- new_one::m stdout ----
debug: probing the door with secret_fixture_value
thread 'new_one::m' panicked at crates/fleetd-x/tests/new_one.rs:9:5:
assertion `left == right` failed: the room names its reason
  left: 0
 right: 1
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace


failures:
    new_one::m

test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out
"""

    def test_a_failed_tests_message_is_its_panic_without_its_prints_or_location(self):
        got = r.parse_cargo(self.CARGO, ["suite"])["suite"]
        self.assertEqual(got["messages"], {"new_one::m": "assertion `left == right` failed: the room names its reason\n"
                                                         "  left: 0\n right: 1"})
        self.assertNotIn("secret_fixture_value", json.dumps(got))
        self.assertNotIn("new_one.rs:9", json.dumps(got))

    def test_a_panic_under_a_numbered_thread_is_read_too(self):
        # rustc 1.9x prints the thread id after its name; a parser keyed on the older line read every message as empty
        out = self.CARGO.replace("thread 'new_one::m' panicked", "thread 'new_one::m' (413) panicked")
        self.assertEqual(r.parse_cargo(out, ["suite"])["suite"]["messages"]["new_one::m"].splitlines()[0],
                         "assertion `left == right` failed: the room names its reason")

    def test_a_build_failure_names_the_compiler_errors_without_the_source_excerpt(self):
        out = ("error[E0425]: cannot find function `knock` in module `door`\n --> crates/fleetd-x/tests/new_one.rs:1:40\n"
               "  |\n1 | #[test] fn k() { assert_eq!(fleetd_x::door::knock(), 2) }\n  |                    ^^^^^ not found\n\n"
               "error: could not compile `fleetd-x` (test \"suite\") due to 1 previous error\n")
        got = r.parse_cargo(out, ["suite"])["suite"]
        self.assertEqual(got["build_errors"], ["error[E0425]: cannot find function `knock` in module `door`"])
        t = {"runner": "cargo", "verify": {"F2P": ["fleetd-x::suite[new_one::]::new_one::k"]}}
        f = r.parent_failures(t, {"fleetd-x::suite[new_one::]": got})
        self.assertEqual([x["test"] for x in f], ["new_one::k"])
        self.assertIn("cannot find function `knock`", f[0]["message"])
        self.assertNotIn("assert_eq", f[0]["message"])

    def test_only_fail_to_pass_tests_are_quoted(self):
        res = r.parse_cargo(self.CARGO, ["suite"])
        red = {"c::suite": res["suite"]}
        t = {"runner": "cargo", "verify": {"F2P": ["c::suite::new_one::m"]}}
        self.assertEqual(r.parent_failures(t, red), [{"test": "new_one::m", "target": "c::suite",
                                                      "message": res["suite"]["messages"]["new_one::m"]}])
        self.assertEqual(r.parent_failures({"runner": "cargo", "verify": {"F2P": []}}, red), [])

    def test_unittest_message_is_the_exception_line(self):
        out = ("test_t (m.T.test_t) ... FAIL\n\n" + "=" * 70 + "\nFAIL: test_t (m.T.test_t)\n" + "-" * 70 +
               "\nTraceback (most recent call last):\n  File \"/x/test_m.py\", line 6, in test_t\n"
               "    self.assertEqual(m.f(2), 6)\nAssertionError: 4 != 6\n\n" + "-" * 70 + "\nRan 1 test in 0.0s\n\nFAILED (failures=1)\n")
        got = r.parse_unittest(out)
        self.assertEqual(got["messages"], {"m.T.test_t": "AssertionError: 4 != 6"})

    def tasks(self):
        def t(i, crate, fast, v2=True, lines=50):
            return {"id": "g5-%d" % i, "runner": "cargo", "crates": [crate], "prompt_source": "row", "prod_lines": lines,
                    "fast_eligible": True, "fast": fast, "targets": [{"crate": crate, "target": "suite", "filters": ["u%d::" % i],
                                                                     "units": ["u%d" % i]}],
                    "brief_v2": "ask %d" % i if v2 else None}
        return [t(1, "a", True), t(2, "a", True, v2=False), t(3, "b", True), t(4, "a", False, lines=40),
                t(5, "c", False, lines=30), t(6, "c", False, v2=False, lines=90)]

    def test_v2_keeps_v1s_fast_tasks_that_have_an_ask_and_replaces_the_mislabeled_one_by_the_same_rule(self):
        ts = self.tasks()
        self.assertEqual(r.pick_fast(ts, 3), ["g5-6", "g5-1", "g5-2"])          # v1: the rule as before
        self.assertEqual(r.pick_fast(ts, 3, "v2"), ["g5-1", "g5-3", "g5-4"])    # v2: g5-2 dropped, g5-4 in its place
        self.assertEqual(r.fast_key("v1"), "fast")
        self.assertEqual(r.fast_key("v2"), "fast_v2")

    def test_routes_gives_v2_lanes_the_v2_prompt_of_the_v2_set_and_v1_by_default(self):
        doc = {"tasks": []}
        for i, (fast, fast_v2) in enumerate(((True, True), (True, False), (False, True))):
            doc["tasks"].append({"id": "g5-%d" % i, "runner": "cargo", "parent": "p" * 40, "landed": "l" * 40, "rows": [],
                                 "subject": "s", "prod_lines": 5, "verify": {"ok": True, "green_s": 9},
                                 "targets": [{"crate": "a", "target": "suite", "filters": []}], "focused": [],
                                 "fast": fast, "fast_v2": fast_v2, "prompt": "v1 brief %d" % i, "prompt_v2": "v2 brief %d" % i})
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        tasks, out = os.path.join(d, "tasks.json"), os.path.join(d, "pieces.json")
        Path(tasks).write_text(json.dumps(doc))
        pieces = {}
        for brief in ("v1", "v2"):
            with redirect_stdout(io.StringIO()):
                r.main(["routes", "--tasks", tasks, "--fast", "--out", out] + (["--brief", brief] if brief == "v2" else []))
            pieces[brief] = {p["replay"]["task"]: p for p in json.loads(Path(out).read_text())["pieces"]}
        self.assertEqual({k: p["prompt"] for k, p in pieces["v1"].items()}, {"g5-0": "v1 brief 0", "g5-1": "v1 brief 1"})
        self.assertNotIn("brief", pieces["v1"]["g5-0"]["replay"])
        self.assertEqual({k: p["prompt"] for k, p in pieces["v2"].items()}, {"g5-0": "v2 brief 0", "g5-2": "v2 brief 2"})
        self.assertEqual(pieces["v2"]["g5-2"]["replay"]["brief"], "v2")

    def test_a_v2_run_on_a_task_without_a_v2_brief_refuses(self):
        with self.assertRaises(ValueError):
            r.task_prompt({"id": "g5-x", "prompt": "p", "prompt_v2": None}, "v2")

    def test_a_mislabeled_task_gets_no_v2_brief(self):
        t = {"id": "g5-x", "parent": "p" * 40, "runner": "cargo", "crates": ["a"], "observed": {"ok": True, "failures": []}}
        self.assertIsNone(r.compose_v2(t, {"mislabeled": True, "why": "no findable ask"}))


class Sessions(unittest.TestCase):
    def file(self, lines):
        f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
        self.addCleanup(os.unlink, f.name)
        f.write("\n".join(json.dumps(x) for x in lines) + "\n")
        f.close()
        return f.name

    def test_pi_session(self):
        call = {"type": "toolCall", "id": "c", "name": "bash", "arguments": {"command": "ls"}}
        lines = [{"type": "session", "version": 3, "id": "s", "timestamp": "2026-12-09T13:30:36.796Z"}]
        for i in range(4):
            lines.append({"type": "message", "timestamp": "2026-12-09T13:3%d:00.000Z" % (i + 1), "message": {
                "role": "assistant", "content": [dict(call, id="c%d" % i)], "model": "qwen4",
                "usage": {"input": 10, "output": 5, "cacheRead": 100}}})
            lines.append({"type": "message", "timestamp": "2026-12-09T13:3%d:01.000Z" % (i + 1), "message": {
                "role": "toolResult", "isError": i == 3, "content": []}})
        lines.append({"type": "compaction", "timestamp": "2026-12-09T13:35:00.000Z"})
        m = r.session_metrics(self.file(lines))
        self.assertEqual((m["kind"], m["turns"], m["tool_calls"], m["tool_errors"], m["compactions"]), ("pi", 4, 4, 1, 1))
        self.assertEqual(m["tokens"], {"input": 40, "output": 20, "cache_read": 400, "cache_write": 0})
        self.assertEqual((m["tool_loops"], m["longest_repeat"]), (1, 4))
        self.assertEqual(m["wall_s"], 240.0)

    def test_pi_json_stream_counts_each_message_once(self):
        """pi -p --mode json (a pool lane's stdout): a message arrives as message_start/update/end and again inside
        turn_end and agent_end; only message_end counts, dated by the message's own epoch-ms timestamp."""
        t0 = 1797008888000
        call = lambda i: {"type": "toolCall", "id": "c%d" % i, "name": "bash", "arguments": {"command": "ls"}}
        lines = [{"type": "session", "version": 3, "id": "s", "timestamp": "2026-12-11T17:08:07.882Z"}, {"type": "agent_start"}]
        for i in range(3):
            a = {"role": "assistant", "content": [call(i)], "model": "qwenlocal", "timestamp": t0 + i * 60000,
                 "usage": {"input": 10, "output": 5, "cacheRead": 100, "cacheWrite": 0, "totalTokens": 115}}
            res = {"role": "toolResult", "toolCallId": "c%d" % i, "isError": i == 2, "content": [], "timestamp": t0 + i * 60000 + 1000}
            lines += [{"type": "turn_start"}, {"type": "message_start", "message": a}, {"type": "message_update", "message": a},
                      {"type": "message_end", "message": a}, {"type": "tool_execution_end", "toolCallId": "c%d" % i},
                      {"type": "message_start", "message": res}, {"type": "message_end", "message": res},
                      {"type": "turn_end", "message": a, "toolResults": [res]}]
        lines += [{"type": "compaction_start", "reason": "threshold"}, {"type": "compaction_end", "reason": "threshold"},
                  {"type": "agent_end", "messages": [{"role": "assistant", "usage": {"input": 999}}]}]
        m = r.session_metrics(self.file(lines))
        self.assertEqual((m["kind"], m["turns"], m["tool_calls"], m["tool_errors"], m["compactions"]), ("pi", 3, 3, 1, 1))
        self.assertEqual(m["tokens"], {"input": 30, "output": 15, "cache_read": 300, "cache_write": 0})
        self.assertEqual((m["tool_loops"], m["longest_repeat"]), (1, 3))
        self.assertEqual(m["wall_s"], 121.0)
        self.assertEqual(m["models"], {"qwenlocal": 3})

    def test_claude_transcript_counts_a_message_once_and_skips_sub_agents(self):
        u = {"input_tokens": 3, "output_tokens": 7, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 1}
        msg = lambda blk: {"type": "assistant", "timestamp": "2026-12-09T10:00:00Z", "message": {
            "id": "m1", "role": "assistant", "model": "model-x", "usage": u, "content": [blk]}}
        lines = [msg({"type": "text", "text": "hi"}),
                 msg({"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}),
                 {"type": "progress", "timestamp": "2026-12-09T10:00:01Z", "message": {
                     "id": "sub", "role": "assistant", "usage": u, "content": [{"type": "tool_use", "id": "t9", "name": "X"}]}},
                 {"type": "user", "timestamp": "2026-12-09T10:00:02Z", "message": {"role": "user", "content": [
                     {"type": "tool_result", "tool_use_id": "t1", "is_error": True}]}}]
        m = r.session_metrics(self.file(lines))
        self.assertEqual((m["kind"], m["turns"], m["tool_calls"], m["tool_errors"]), ("claude-code", 1, 1, 1))
        self.assertEqual(m["tokens"]["output"], 7)


def pi_stream(turns, model="m"):
    lines = [{"type": "session", "version": 3, "id": "s"}]
    for i in range(turns):
        lines.append({"type": "message_end", "message": {"role": "assistant", "model": model, "timestamp": 1797000000000 + i * 1000,
                      "content": [{"type": "toolCall", "id": "c%d" % i, "name": "read", "arguments": {"path": str(i)}}],
                      "usage": {"input": 1, "output": 2, "cacheRead": 0, "cacheWrite": 0}}})
    return "\n".join(json.dumps(x) for x in lines) + "\n"


class LaneProcess(unittest.TestCase):
    """A pool lane's session lives on the node that ran it; lane-metrics keys its numbers by the patch it left, and the
    scorecard joins them onto the screen row that scored that patch."""
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)

    def lane(self, name, files):
        p = os.path.join(self.d, "lanes", name)
        os.makedirs(p)
        for f, text in files.items():
            Path(p, f).write_text(text)
        return p

    def test_a_lane_round_sums_its_draft_and_fix_sessions_and_names_its_patch(self):
        p = self.lane("w-d0-99101-replay-g5-aaa", {".pi1.stdout": pi_stream(3), ".pi1f1.stdout": pi_stream(2),
                                                    ".pi1.stderr": "", "port.patch": "PATCH-1"})
        self.lane("w-d0-5-port-fleet-x", {".pi1.stdout": pi_stream(1), "port.patch": "P"})     # not a replay lane
        self.lane("w-hc-99102-replay-g5-bbb", {".pi1.stdout": pi_stream(1)})                  # no patch: nothing to join
        self.lane("w-scratch", {"port.patch": "P"})                                          # not a lane tree
        recs = r.lane_metrics(p)
        self.assertEqual(len(recs), 1)
        x = recs[0]
        self.assertEqual((x["backend"], x["idx"], x["slug"], x["round"]), ("d0", 99101, "replay-g5-aaa", 1))
        self.assertEqual(x["patch_sha256"], hashlib.sha256(b"PATCH-1").hexdigest())
        self.assertEqual((x["process"]["turns"], x["process"]["tokens_total"]), (5, 15))
        out = io.StringIO()
        with redirect_stdout(out):
            r.main(["lane-metrics", os.path.join(self.d, "lanes")])
        self.assertEqual([json.loads(l)["lane"] for l in out.getvalue().splitlines()], ["w-d0-99101-replay-g5-aaa"])

    def test_the_scorecard_takes_a_rows_process_from_the_lane_that_wrote_its_candidate(self):
        res = os.path.join(self.d, "results")
        os.makedirs(res)
        tasks = os.path.join(self.d, "tasks.json")
        Path(tasks).write_text(json.dumps({"tasks": [{"id": "g5-aaa", "hosted": {}}, {"id": "g5-bbb", "hosted": {}}]}))
        sha = hashlib.sha256(b"PATCH-1").hexdigest()
        rows = [{"arm": "loc", "task": "g5-aaa", "cand": "replay-g5-aaa-99101", "candidate_sha256": sha, "verdict": "pass", "resolved": True},
                {"arm": "loc", "task": "g5-bbb", "cand": "replay-g5-bbb-99102", "candidate_sha256": "other", "verdict": "wrong-change"}]
        Path(res, "loc.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        proc = r.summarize("pi", [])
        lanes = [{"slug": "replay-g5-aaa", "idx": 99101, "patch_sha256": sha, "process": dict(proc, turns=7, tokens_total=70)},
                 {"slug": "replay-g5-bbb", "idx": 99102, "patch_sha256": "not-the-scored-patch", "process": dict(proc, turns=9)}]
        Path(res, "lanes-node.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lanes))
        out = io.StringIO()
        with mock.patch.object(r, "RESULTS", res), redirect_stdout(out):
            r.main(["scorecard", "--tasks", tasks])
        card = json.loads(out.getvalue())["arms"]["loc"]
        self.assertEqual(json.loads(out.getvalue())["rows"], 2)            # lanes-*.jsonl is not read as score rows
        self.assertEqual((card["process"]["with_session"], card["process"]["turns_median"]), (1, 7))


JUDGE = """import sys
t = sys.stdin.read()
a = t.split("=== CHANGE A ===")[1].split("=== CHANGE B ===")[0]
b = t.split("=== CHANGE B ===")[1]
print("VOTE A" if "GOOD" in a else "VOTE B" if "GOOD" in b else "VOTE TIE")
"""


class PairwiseAgainstAnArm(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)
        self.res = os.path.join(self.d, "results")
        os.makedirs(os.path.join(self.res, "candidates"))
        self.tasks = os.path.join(self.d, "tasks.json")
        Path(self.tasks).write_text(json.dumps({"tasks": [
            {"id": "t1", "brief": "v1 brief", "brief_v2": "THE V2 BRIEF", "hosted": {}},
            {"id": "t2", "brief": "b", "hosted": {}}, {"id": "t3", "brief": "b", "hosted": {}}]}))
        Path(self.d, "judge.py").write_text(JUDGE)

    def rows(self, arm, cands):
        rows = []
        for task, text in cands.items():
            sha = hashlib.sha256(text.encode()).hexdigest()
            Path(self.res, "candidates", sha[:16] + ".patch").write_text(text)
            rows.append({"arm": arm, "task": task, "brief": "v2", "candidate_sha256": sha, "verdict": "wrong-change",
                         "candidate_path": "candidates/%s.patch" % sha[:16]})
        Path(self.res, arm + ".jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))

    def judge(self, *extra):
        out = io.StringIO()
        with mock.patch.object(r, "RESULTS", self.res), redirect_stdout(out):
            r.main(["judge", "--tasks", self.tasks, "--arm", "loc", "--family", "third", "--judge-cmd",
                    "%s %s" % (sys.executable, os.path.join(self.d, "judge.py")), *extra])
        return [json.loads(l) for l in out.getvalue().splitlines()]

    def test_the_hosted_arms_candidate_is_the_reference_in_both_orders(self):
        self.rows("loc", {"t1": "local GOOD", "t2": "local plain", "t3": "local only"})
        self.rows("hosted-x", {"t1": "hosted plain", "t2": "hosted GOOD"})
        got = self.judge("--against", "hosted-x")
        votes = {v["task"]: v for v in got if "task" in v}
        self.assertEqual({k: v["result"] for k, v in votes.items()}, {"t1": "local", "t2": "hosted"})
        self.assertEqual(votes["t1"]["orders"], {"AB": "B", "BA": "A"})
        self.assertEqual(votes["t1"]["against"], "hosted-x")
        self.assertEqual(votes["t1"]["reference_sha256"], hashlib.sha256(b"hosted plain").hexdigest())
        self.assertEqual(got[-1], {"skipped_no_reference": ["t3"], "against": "hosted-x"})
        self.assertEqual(self.judge("--against", "hosted-x"), [{"skipped_no_reference": ["t3"], "against": "hosted-x"}])  # voted once
        out = io.StringIO()
        with mock.patch.object(r, "RESULTS", self.res), redirect_stdout(out):
            r.main(["scorecard", "--tasks", self.tasks])
        self.assertEqual(json.loads(out.getvalue())["arms"]["loc"]["pairwise"], {"hosted-x by third": {"local": 1, "hosted": 1}})

    def test_a_changed_reference_retires_the_old_vote_and_is_judged_again(self):
        self.rows("loc", {"t1": "local plain"})
        self.rows("hosted-x", {"t1": "hosted GOOD"})
        self.assertEqual(self.judge("--against", "hosted-x")[0]["result"], "hosted")

        self.rows("hosted-x", {"t1": "hosted plain"})

        def scorecard():
            out = io.StringIO()
            with mock.patch.object(r, "RESULTS", self.res), redirect_stdout(out):
                r.main(["scorecard", "--tasks", self.tasks])
            return json.loads(out.getvalue())["arms"]["loc"]["pairwise"]

        self.assertEqual(scorecard(), {})
        self.assertEqual(self.judge("--against", "hosted-x")[0]["result"], "TIE")
        self.assertEqual(self.judge("--against", "hosted-x"), [])
        self.assertEqual(scorecard(), {"hosted-x by third": {"TIE": 1}})

    def test_a_quoted_vote_in_explanation_does_not_cast_a_vote(self):
        self.rows("loc", {"t1": "x"})
        self.rows("hosted-x", {"t1": "y"})
        Path(self.d, "judge.py").write_text("print('I cannot decide. The example says VOTE A but that is not my vote.')\n")
        self.assertIn("no_vote", self.judge("--against", "hosted-x")[0])
        self.assertFalse(os.path.exists(os.path.join(self.res, "votes-loc.jsonl")))

    def test_a_judge_that_fails_casts_no_vote_and_is_asked_again(self):
        self.rows("loc", {"t1": "x"})
        self.rows("hosted-x", {"t1": "y"})
        Path(self.d, "judge.py").write_text("import sys\nsys.stdin.read()\nprint('upstream 429', file=sys.stderr)\nsys.exit(1)\n")
        got = self.judge("--against", "hosted-x")
        self.assertEqual(len(got), 1)
        self.assertIn("upstream 429", got[0]["no_vote"])
        self.assertFalse(os.path.exists(os.path.join(self.res, "votes-loc.jsonl")))
        Path(self.d, "judge.py").write_text(JUDGE)
        self.assertEqual(self.judge("--against", "hosted-x")[0]["result"], "TIE")

    def test_the_judge_reads_the_brief_the_run_was_given(self):
        seen = os.path.join(self.d, "seen.txt")
        Path(self.d, "judge.py").write_text("import sys\nopen(%r, 'a').write(sys.stdin.read())\nprint('VOTE TIE')\n" % seen)
        self.rows("loc", {"t1": "x"})
        self.rows("hosted-x", {"t1": "y"})
        self.assertEqual(self.judge("--against", "hosted-x")[0]["result"], "TIE")
        self.assertIn("THE V2 BRIEF", Path(seen).read_text())

    def test_ask_reads_the_streamed_reply_not_the_reasoning(self):
        chunk = lambda d: "data: " + json.dumps({"choices": [{"delta": d}]})
        lines = [b": keepalive", chunk({"reasoning_content": "VOTE B maybe"}).encode(), chunk({"content": "VOTE "}).encode(),
                 b"", chunk({"content": "A\nwhy"}).encode(), b"data: [DONE]"]
        self.assertEqual(r.sse_text(lines), "VOTE A\nwhy")
        with self.assertRaises(ValueError):
            r.sse_text(lines[:-1])
        thought_only = [chunk({"reasoning_content": "hmm"}).encode(),
                        ("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]})).encode(), b"data: [DONE]"]
        with self.assertRaisesRegex(ValueError, "finish_reason length"):
            r.sse_text(thought_only)

    def test_an_order_flip_is_a_tie_and_an_abstain_unknown(self):
        self.assertEqual(r.fold_votes({"AB": "A", "BA": "A"}), "TIE")
        self.assertEqual(r.fold_votes({"AB": "A", "BA": "B"}), "hosted")
        self.assertEqual(r.fold_votes({"AB": "B", "BA": "ABSTAIN"}), "UNKNOWN")


FAKE_FAB = """#!/bin/sh
# a fab client: records its argv and FAB_CANCEL_ON_EXIT; FAKE_FAB_MODE ok|wall end at once, hang|queued wait for TERM and cancel
printf '%s\\n' "$@" > "$FAKE_FAB_DIR/argv"; echo "$FAB_CANCEL_ON_EXIT" > "$FAKE_FAB_DIR/env"
J=job_aaaaaaaaaaaaaaaaaaaaaaaa
case "$FAKE_FAB_MODE" in
  ok) echo "fab: job $J: RUNNING node1"; echo "CASE_TEST_RC=0 CASE_PASSED=1"; echo "fab: exit=0"; exit 0;;
  wall) echo "fab: job $J: RUNNING node1"; echo "[fab] attempt att_1 exceeded timeout"; echo "fab: exit=90"; exit 90;;
esac
trap 'echo TERM >> "$FAKE_FAB_DIR/signals"; echo "fab: job $J: CANCELLED -"; exit 130' TERM
if [ "$FAKE_FAB_MODE" = hang ]; then echo "fab: job $J: RUNNING node1"; else echo "fab: job $J: ACCEPTED - (queued)"; fi
sleep 30 & wait $!
"""


class FabBounded(unittest.TestCase):
    """A screen's timeout SIGKILLed the fab client and a killed client keeps its job (one held a build node 109 min). A
    check's fab job carries fabd's wall and a cancel on TERM; a job that ran past it is a timeout verdict."""
    def test_a_hung_check_is_cancelled_and_scored_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(d + "/bin")
            Path(d + "/bin/fab").write_text(FAKE_FAB)
            os.chmod(d + "/bin/fab", 0o755)
            t = {"id": "g5-abc", "project": "fleet", "parent": "p" * 40, "runner": "cargo", "hidden_files": [], "targets": [], "focused": [],
                 "fast": False}
            with mock.patch.dict(os.environ, {"PATH": d + "/bin:" + os.environ["PATH"], "FAKE_FAB_DIR": d, "FAKE_FAB_MODE": "hang"}), \
                    mock.patch.object(r, "RUNNER", "fab"), mock.patch.object(r, "FAB_CHECK_TIMEOUT_S", 1), \
                    mock.patch.object(r, "diff", lambda *a, **k: ""), mock.patch.object(r, "repo_of", lambda p: d), \
                    mock.patch.object(r, "keep_candidate", lambda c, s: "x.patch"):
                row = r.score_one(t, "cand", "arm")
            argv = Path(d + "/argv").read_text().split("\n")
            self.assertEqual(argv[argv.index("--wall-min") + 1], "1")
            self.assertIn("--cancel-on-exit", argv)
            self.assertLess(argv.index("--cancel-on-exit"), argv.index("--"))
            self.assertEqual(Path(d + "/signals").read_text().strip(), "TERM")     # one attempt, cancelled; never resubmitted
            self.assertEqual((row["verdict"], row["resolved"]), ("timeout", False))
            self.assertTrue(row["why"].startswith("TIMEOUT"), row["why"])


class ScreenProtocol(unittest.TestCase):
    def test_port_screen_lines_from_a_replay_score(self):
        tasks = {"tasks": [{"id": "g5-abc", "prompt": "p"}]}
        tf = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        self.addCleanup(os.unlink, tf.name)
        json.dump(tasks, tf)
        tf.close()
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for name, data in (("manifest.json", json.dumps([{"cand": "replay-g5-abc-7", "patch": "x.patch"}]).encode()),
                               ("x.patch", b"diff --git a/crates/a/src/x.rs b/crates/a/src/x.rs\n")):
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tar.addfile(ti, io.BytesIO(data))
        seen = {}
        def fake_score(t, patch, arm, apply_args, extra=None):
            seen.update(task=t["id"], apply_args=apply_args)
            return {"verdict": "wrong-change", "resolved": False, "hidden": {"a::suite": "fail"}, "new_red": [], "job": "job_x",
                    "closeness": {"line_jaccard": 0.1}}
        stdin = mock.Mock()
        stdin.buffer.read.return_value = buf.getvalue()
        out = io.StringIO()
        with mock.patch.object(r, "score_one", fake_score), mock.patch.object(r, "append_row"), \
                mock.patch.object(r.sys, "stdin", stdin), redirect_stdout(out):
            r.main(["screen", "--tasks", tf.name, "--repo", "/x", "--slots", "/y", "--n", "1"])
        text = out.getvalue()
        self.assertEqual(seen, {"task": "g5-abc", "apply_args": ("-p1", "--directory=rust")})
        self.assertIn("CAND replay-g5-abc-7 both=False gen3=True", text)
        self.assertIn("STRICT replay-g5-abc-7 pass=False", text)
        self.assertTrue(text.rstrip().endswith("PORTSCREEN_DONE 1"))


if __name__ == "__main__":
    unittest.main()
