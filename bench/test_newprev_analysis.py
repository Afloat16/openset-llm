import contextlib
import io
import unittest
from unittest.mock import patch

import analyze


def row(arm, prompt="one", reply="same", box="e2", **values):
    return dict({"_box": box, "prompt_id": prompt, "arm": arm, "rep": 1,
                 "decode_tok_s": 10.0, "sha256": reply}, **values)


class NewPreviousAnalysisTest(unittest.TestCase):
    def identity_cells(self, rows):
        output = io.StringIO()
        with patch.object(analyze, "load", return_value=rows), \
             patch.object(analyze, "OUT", {}), patch.object(analyze, "REG", []), \
             contextlib.redirect_stdout(output):
            analyze.newprev()
        return {line.split("|")[2].strip(): line.split("|")[-2].strip()
                for line in output.getvalue().splitlines() if line.startswith("| Ice Lake |")}

    def test_unmatched_and_failed_rows_do_not_dilute_identity(self):
        rows = [row(arm) for arm in ("ours", "prev", "ours_ns", "prev_ns")]
        rows += [row("prev", "missing"), row("prev_ns", "missing"),
                 row("ours", "missing", error="request failed")]
        self.assertEqual(self.identity_cells(rows)["e2"], "1/1 / 1/1")

    def test_each_mode_has_its_own_comparable_pair_count(self):
        rows = [row(arm) for arm in ("ours", "prev", "ours_ns", "prev_ns")]
        rows += [row("ours", "two", "different"), row("prev", "two"), row("prev_ns", "two")]
        self.assertEqual(self.identity_cells(rows)["e2"], "1/2 / 1/1")

    def test_pooled_rows_pair_within_each_box(self):
        rows = [row(arm) for arm in ("ours", "prev", "ours_ns", "prev_ns")]
        rows += [row("prev", box="e3"), row("prev_ns", box="e3")]
        cells = self.identity_cells(rows)
        self.assertEqual(cells["e2"], "1/1 / 1/1")
        self.assertEqual(cells["e3"], "0/0 / 0/0")
        self.assertEqual(cells["pooled"], "1/1 / 1/1")

    def test_complete_pairs_keep_matching_and_different_replies(self):
        rows = [row(arm) for arm in ("ours", "prev", "ours_ns", "prev_ns")]
        rows += [row(arm, "two", "new" if arm.startswith("ours") else "old")
                 for arm in ("ours", "prev", "ours_ns", "prev_ns")]
        self.assertEqual(self.identity_cells(rows)["e2"], "1/2 / 1/2")


if __name__ == "__main__":
    unittest.main()
