import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

from evaluate import last_error_line, run


class EvaluationOutputTest(unittest.TestCase):
    def test_binary_stdout_does_not_change_a_passing_exit_status(self):
        self.assertEqual(run("import os\nos.write(1, b'\\xff')\nassert 2 + 2 == 4"), (True, ""))

    def test_binary_stderr_keeps_a_readable_failure(self):
        self.assertEqual(run("import os, sys\nos.write(2, b'error: \\xff\\n')\nsys.exit(7)"),
                         (False, "error: \ufffd"))

    def test_binary_stderr_does_not_change_a_passing_exit_status(self):
        self.assertEqual(run("import os\nos.write(2, b'\\xff')"), (True, ""))

    def test_text_diagnostics_and_empty_stderr_keep_their_meaning(self):
        self.assertEqual(run("raise ValueError('caf\u00e9')"), (False, "ValueError: caf\u00e9"))
        self.assertEqual(run("import sys\nsys.exit(7)"), (False, "rc 7"))

    def test_large_stderr_does_not_accumulate_in_the_grader(self):
        source = r"""
import os, sys
for _ in range(128):
    os.write(2, b'x' * 65536)
os.write(2, b'\nfinal failure\n')
sys.exit(1)
"""
        tracemalloc.start()
        try:
            result = run(source)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(result, (False, "final failure"))
        self.assertLess(peak, 2 << 20, "the parent retained the generated stderr stream")

    def test_stderr_trimming_and_long_line_prefix_are_preserved(self):
        for stderr in (
            " \t\n first error \r\n\n\t ",
            "first error\n  final error  \n \t",
            " \nfirst error\n" + " " * 300 + "final error\n",
            "first error\n  prefix " + "x" * 40000 + "   \n",
            " \t\n" * 10000,
            "first\u2028second\x85  caf\u00e9\r\n",
        ):
            with self.subTest(stderr=stderr[:50]):
                source = f"import os, sys\nos.write(2, {stderr.encode()!r})\nsys.exit(7)"
                expected = (stderr.strip().splitlines() or ["rc 7"])[-1][:200]
                self.assertEqual(run(source), (False, expected))

    def test_error_line_is_independent_of_chunk_boundaries(self):
        stderr = " \nfirst\r\n  caf\u00e9 " + "x " * 10000 + "\u2028\t \r\n"
        expected = stderr.strip().splitlines()[-1][:200]
        for size in (1, 7, 8192):
            with self.subTest(size=size):
                chunks = (stderr[i:i + size] for i in range(0, len(stderr), size))
                self.assertEqual(last_error_line(chunks), expected)

    def test_multibyte_diagnostic_can_arrive_one_byte_at_a_time(self):
        read = os.read
        with patch("evaluate.os.read", side_effect=lambda fd, size: read(fd, min(size, 1))):
            self.assertEqual(run("raise ValueError('caf\u00e9')"), (False, "ValueError: caf\u00e9"))

    def test_grading_continues_after_a_reply_writes_binary_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            problems = root / "problems.jsonl"
            problems.write_text("\n".join(json.dumps({
                "id": pid, "entry_point": "answer", "src_prompt": "def answer():\n",
                "test": "assert answer() == 42",
            }) for pid in ("first", "second")))
            outputs = root / "outputs" / "arm"
            outputs.mkdir(parents=True)
            (outputs / "first.r0.txt").write_text(
                "import os\ndef answer():\n    os.write(1, b'\\xff')\n    return 42\n")
            (outputs / "second.r0.txt").write_text("def answer():\n    return 42\n")
            result = subprocess.run([sys.executable, str(Path(__file__).with_name("evaluate.py")),
                                     str(problems), str(root)], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual([row["prompt_id"] for row in rows], ["first", "second"])
            for row in rows:
                self.assertTrue(row["pass"])
                self.assertTrue(row["pass_raw"])
                self.assertEqual(row["err"], "")
                self.assertEqual(row["err_raw"], "")


if __name__ == "__main__":
    unittest.main()
