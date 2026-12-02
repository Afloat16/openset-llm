import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class AttentionSettings(unittest.TestCase):
    def test_concurrent_first_use_of_attention_settings(self):
        compiler = shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')
        if compiler is None:
            self.skipTest('needs a C++ compiler')
        flags = ['-fsanitize=thread', '-g'] if os.environ.get('OPENSET_TSAN') == '1' else []
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / 'settings'
            build = subprocess.run([compiler, '-std=c++17', '-O1', '-pthread', *flags,
                                    '-I', str(ROOT / 'kernels'),
                                    str(ROOT / 'tests/attention_settings.cpp'), '-o', str(executable)],
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            env = {key: value for key, value in os.environ.items() if not key.startswith('GGML_ATTN')}
            for overrides, args in (({}, []), ({'GGML_ATTN': '0', 'GGML_ATTN_PF': '0',
                                               'GGML_ATTN_Q16': '0', 'GGML_ATTN_ULP': '1',
                                               'GGML_ATTN_BQ': '4'}, ['disabled'])):
                with self.subTest(settings=overrides):
                    result = subprocess.run([str(executable), *args], env={**env, **overrides},
                                            capture_output=True, text=True, timeout=20)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
