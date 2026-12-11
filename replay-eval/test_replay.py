#!/usr/bin/env python3
"""replay.py: the miner's classification and target resolution, the cargo and session parsers, the pool screen
protocol. No fab, no network: a throwaway git repo stands in for gen5."""
import importlib.util
import io
import json
import re
import os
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
