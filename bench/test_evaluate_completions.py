import json
from pathlib import Path
import unittest

from evaluate import program, run


COMPLETION = '''    for i, left in enumerate(numbers):
        for right in numbers[i + 1:]:
            if abs(left - right) < threshold:
                return True
    return False
'''


class HumanEvalCompletionGradingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Path(__file__).with_name('problems_q160.jsonl').open() as f:
            cls.problem = next(p for p in map(json.loads, f) if p['id'] == 'he-0')

    def assert_passes(self, reply):
        for clean in (False, True):
            with self.subTest(clean=clean):
                self.assertEqual(run(program(self.problem, reply, clean)), (True, ''))

    def test_function_body_completion_uses_the_shipped_prompt_and_tests(self):
        self.assert_passes(COMPLETION)

    def test_fenced_function_body_completion(self):
        self.assert_passes('```python\n' + COMPLETION + '```\n')

    def test_truncated_completion_keeps_its_complete_body(self):
        reply = COMPLETION + '    unfinished = (\n'
        self.assertEqual(run(program(self.problem, reply, True)), (True, ''))
        self.assertFalse(run(program(self.problem, reply, False))[0])

    def test_completion_example_assertion_is_only_removed_for_clean_grading(self):
        reply = COMPLETION + 'assert False\n'
        self.assertEqual(run(program(self.problem, reply, True)), (True, ''))
        self.assertFalse(run(program(self.problem, reply, False))[0])

    def test_completion_main_demo_is_still_removed(self):
        self.assert_passes(COMPLETION + 'if __name__ == "__main__":\n    raise RuntimeError("example")\n')

    def test_complete_function_definition_does_not_duplicate_the_prompt(self):
        reply = self.problem['src_prompt'] + COMPLETION
        self.assert_passes(reply)
        for clean in (False, True):
            self.assertEqual(program(self.problem, reply, clean).count('def has_close_elements('), 1)

    def test_incorrect_completion_is_still_rejected(self):
        for clean in (False, True):
            with self.subTest(clean=clean):
                self.assertFalse(run(program(self.problem, '    return False\n', clean))[0])

    def test_program_without_entry_point_keeps_sanitization(self):
        problem = {'entry_point': '', 'src_prompt': '', 'test': 'assert answer() == 42'}
        reply = 'def answer():\n    return 42\nassert False\n'
        self.assertEqual(run(program(problem, reply, True)), (True, ''))
        self.assertFalse(run(program(problem, reply, False))[0])


if __name__ == '__main__':
    unittest.main()
