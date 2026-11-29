"""Grade generated code (runs ON a throwaway box: generated code is executed). For every outputs/<arm>/<id>.r0.txt:
extract the code (the fenced block that defines the entry point, else the first fenced block, else the raw text; an
unclosed fence = truncated reply, taken to the end), cut a top-level `if __name__ == "__main__":` tail, prepend the
HumanEval prompt when the entry point is not defined, append the tests, run `python3 -I` in a fresh temp dir with a 10 s
timeout and a 2 GB address-space cap. Pass = exit 0. Same rules for every arm.
Two grades per reply: `pass` = EvalPlus-style sanitized (drop trailing lines until the code parses, i.e. a reply cut at
the token cap keeps its complete part; keep only imports, defs, classes and assignments, so the model's own example
asserts/prints do not count); `pass_raw` = the code exactly as written (its own asserts included).
    python3 evaluate.py problems.jsonl <results dir> > <results dir>/graded.jsonl
"""
import ast
import codecs
import io
import json
import os
import re
import resource
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import tokenize

# A closing fence occupies its own line and is at least as long as the opener.
# Inline backticks and shorter fences are part of the generated Python source.
FENCE = re.compile(r"^ {0,3}(`{3,})[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n"
                   r"(.*?)(?:^ {0,3}\1`*[ \t]*(?:\r?\n|\Z)|\Z)", re.M | re.S)


def extract(text: str, entry: str) -> str:
    blocks = [b for _, lang, b in FENCE.findall(text) if lang.lower() in ("", "python", "py", "python3")]
    if not blocks:
        return text
    for b in blocks:
        if entry and re.search(rf"^\s*def {re.escape(entry)}\s*\(", b, re.M):
            return b
    return blocks[0]


def sanitize(code: str) -> str:
    lines = code.splitlines()
    while lines:
        try:
            tree = ast.parse("\n".join(lines))
            break
        except SyntaxError:
            lines.pop()
    else:
        return ""
    keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)
    # Function/class source segments start at the definition, after any decorators.
    # Unparse the complete node so sanitized grading keeps decorator semantics.
    return "\n".join(ast.unparse(n) for n in tree.body if isinstance(n, keep))


def before_main(code: str) -> str:
    # A guard-looking line can be inside a string or docstring. Only a real
    # column-zero `if` token starts the top-level demo we want to discard.
    lines = code.splitlines(keepends=True)
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            if token.type == tokenize.NAME and token.string == "if" and token.start[1] == 0:
                if re.match(r"if __name__\s*==\s*['\"]__main__['\"]\s*:", token.line):
                    return "".join(lines[:token.start[0] - 1])
    except (tokenize.TokenError, IndentationError):
        pass  # sanitize() handles incomplete replies; raw grading keeps their errors.
    return code


def program(p: dict, text: str, clean: bool) -> str:
    code = extract(text, p["entry_point"])
    code = before_main(code)
    if clean:
        code = sanitize(code)
    if p["entry_point"] and not re.search(rf"^\s*def {re.escape(p['entry_point'])}\s*\(", code, re.M):
        code = p["src_prompt"] + code
    return code + "\n\n" + p["test"]


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    os.setsid()


def stderr_chunks(proc, deadline):
    # Read only available bytes so a silent process cannot defeat the deadline.
    decoder = codecs.getincrementaldecoder(proc.stderr.encoding)(errors="replace")
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stderr, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(proc.args, 10)
            if not selector.select(remaining):
                continue
            chunk = os.read(proc.stderr.fileno(), 8192)
            yield decoder.decode(chunk, final=not chunk)
            if not chunk:
                return


def last_error_line(chunks) -> str:
    # Match stderr.strip().splitlines()[-1][:200] without retaining an unbounded
    # line. Keep its prefix and track the final non-whitespace position separately.
    endings = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
    prefix = last = ""
    length = content_end = 0
    started = False
    for chunk in chunks:
        for part in chunk.splitlines(keepends=True):
            text = part.rstrip(endings)
            if not started:
                text = text.lstrip()
                started = bool(text)
            prefix += text[:200 - len(prefix)]
            stripped = text.rstrip()
            if stripped:
                content_end = length + len(stripped)
            length += len(text)
            if part[-1] in endings:
                if content_end:
                    last = prefix[:content_end]
                prefix = ""
                length = content_end = 0
    return prefix[:content_end] if content_end else last


def run(src: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "prog.py")
        open(f, "w").write(src)
        # Only the exit status and the last stderr line affect grading. Generated
        # programs may write arbitrary bytes; decoding them must not abort the batch.
        with subprocess.Popen([sys.executable, "-I", f], cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              preexec_fn=limits, stdin=subprocess.DEVNULL, text=True, errors="replace") as proc:
            try:
                try:
                    deadline = time.monotonic() + 10
                    err = last_error_line(stderr_chunks(proc, deadline))
                    proc.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    return False, "timeout"
                if proc.returncode == 0:
                    return True, ""
                return False, err or "rc %d" % proc.returncode
            finally:
                # limits() creates a session; children belong to this evaluation too.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


def main():
    probs = {p["id"]: p for p in map(json.loads, open(sys.argv[1]))}
    root = os.path.join(sys.argv[2], "outputs")
    for arm in sorted(os.listdir(root)):
        for fn in sorted(os.listdir(os.path.join(root, arm))):
            pid = fn.rsplit(".r", 1)[0]
            text = open(os.path.join(root, arm, fn)).read()
            ok, err = run(program(probs[pid], text, True))
            ok_raw, err_raw = run(program(probs[pid], text, False))
            print(json.dumps({"arm": arm, "prompt_id": pid, "pass": ok, "err": err, "pass_raw": ok_raw,
                              "err_raw": err_raw}), flush=True)


if __name__ == "__main__":
    main()
