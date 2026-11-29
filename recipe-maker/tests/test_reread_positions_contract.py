#!/usr/bin/env python3
"""Contract tests for the author's 3c7c1c9 parser and its bounded successor."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

MODULE = Path(os.environ.get("REREAD_PARSER", str(Path(__file__).resolve().parent.parent / "tools/reread_positions.py")))
spec = importlib.util.spec_from_file_location("parser_under_test", MODULE)
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


def header(prompt=20000, reused=3072):
    return (f"strata serve: re-read {prompt - reused} of {prompt} prompt tokens "
            f"(reused {reused} from another slot's shared prefix); cause: nothing held goes deeper")


def pos(role, request=42, prompt=20000, slot=3, held=20000, common=5000,
        active=0, cached=1, tainted=0, cvec=1, end="token_diff", first_diff=None):
    diff = common if first_diff is None else first_diff
    return (f"strata serve: reread-prefix positions request={request} prompt_tokens={prompt} "
            f"role={role} slot={slot} held_tokens={held} common_tokens={common} first_diff={diff} "
            f"end={end} cached={cached} active={active} tainted={tainted} partial=0 cvec_match={cvec}")


def log(common=5000, reused=3072, **flags):
    return "\n".join([header(reused=reused), pos("admitted", common=common),
                      pos("best_token_match", common=common, **flags)])


def invoke(text, as_json=True):
    with tempfile.TemporaryDirectory(prefix="reread-contract-") as directory:
        path = Path(directory) / "engine.txt"
        path.write_text(text + "\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = rp.main(["reread_positions.py", str(path)] + (["--json"] if as_json else []))
        assert rc == 0, out.getvalue()
        return json.loads(out.getvalue()) if as_json else out.getvalue()


class Contract(unittest.TestCase):
    def test_positive_gap(self):
        self.assertEqual(invoke(log())[0]["gap"], 1928)

    def test_measured_zero(self):
        self.assertEqual(invoke(log(common=3072))[0]["gap"], 0)
        self.assertNotIn("predates the diagnostic", invoke(log(common=3072), False))

    def test_negative_raw_gap_is_not_clamped_into_unknown(self):
        self.assertEqual(invoke(log(common=5000, reused=6000))[0]["gap"], -1000)

    def test_active_shared_donor_not_ruled_out(self):
        self.assertIs(invoke(log(active=1))[0]["not_ruled_out"], True)

    def test_idle_uncached_slot_ruled_out(self):
        self.assertIs(invoke(log(cached=0))[0]["not_ruled_out"], False)

    def test_chunk_is_only_explicit_candidate(self):
        row = invoke(log())[0]
        self.assertNotIn("chunk", row)
        self.assertEqual(row["chunk_candidate"], 3072)

    def test_missing_evidence_stays_unknown(self):
        row = invoke(header())[0]
        self.assertIsNone(row["best_common"])
        self.assertIsNone(row["gap"])

    def test_both_roles_must_match_header_prompt(self):
        text = "\n".join([header(), pos("admitted", prompt=20001), pos("best_token_match", prompt=20001)])
        self.assertIsNone(invoke(text)[0]["best"], "both agreeing roles must still match the reread header")

    def test_request_ids_must_agree(self):
        text = "\n".join([header(), pos("admitted", request=1), pos("best_token_match", request=2)])
        self.assertIsNone(invoke(text)[0]["best"])

    def test_duplicate_admitted_is_not_overwritten(self):
        text = "\n".join([header(), pos("admitted"), pos("admitted"), pos("best_token_match")])
        self.assertIsNone(invoke(text)[0]["best"], "a duplicate role cannot silently replace evidence")

    def test_orphan_best_is_not_pair(self):
        self.assertIsNone(invoke(header() + "\n" + pos("best_token_match"))[0]["best"], "orphan best is not a pair")

    def test_malformed_role_breaks_join(self):
        text = "\n".join([header(), "strata serve: reread-prefix positions request=42",
                           pos("admitted"), pos("best_token_match")])
        self.assertIsNone(invoke(text)[0]["best"])

    def test_no_slot_is_unknown_not_negative_measurement(self):
        flags = dict(slot=-1, held=-1, common=-1, first_diff=-1, end="no_slot", cached=0, cvec=0)
        row = invoke("\n".join([header(), pos("admitted", **flags), pos("best_token_match", **flags)]))[0]
        self.assertIsNone(row["best_common"], "no_slot/-1 is absent evidence")
        self.assertIsNone(row["gap"])
        self.assertIsNone(row["same_slot"])

    def test_no_slot_text_does_not_date_log(self):
        flags = dict(slot=-1, held=-1, common=-1, first_diff=-1, end="no_slot", cached=0, cvec=0)
        text = invoke("\n".join([header(), pos("admitted", **flags), pos("best_token_match", **flags)]), False)
        self.assertIn("no usable numeric best-slot positions", text)
        self.assertNotIn("predates the diagnostic", text)

    def test_impossible_common_not_measured(self):
        self.assertIsNone(invoke(log(common=20001))[0]["best_common"])

    def test_repeated_request_zero_does_not_merge_headers(self):
        text = "\n".join([header(), pos("admitted", request=0), header(),
                           pos("admitted", request=0), pos("best_token_match", request=0)])
        rows = invoke(text)
        self.assertIsNone(rows[0]["best"])
        self.assertEqual(rows[1]["gap"], 1928)

    def test_intervening_non_position_log_does_not_destroy_pair(self):
        text = "\n".join([header(), pos("admitted"), "unrelated host profiler event", pos("best_token_match")])
        self.assertEqual(invoke(text)[0]["gap"], 1928)


if __name__ == "__main__":
    unittest.main(verbosity=2)
