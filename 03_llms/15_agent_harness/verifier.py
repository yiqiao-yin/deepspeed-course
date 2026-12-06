"""
Run a candidate solution against a task's tests, and say only pass or fail.

THIS EXECUTES MODEL-GENERATED CODE. Read this before changing it.
------------------------------------------------------------------
Every candidate is run in a SEPARATE PROCESS with a wall-clock timeout, not
with `exec()` in this interpreter. That is not ceremony:

  * an infinite loop in one candidate would otherwise hang the whole
    experiment, and best-of-N means hundreds of candidates per run;
  * `sys.exit()`, a segfault in a C extension, or runaway memory would take
    the harness down with it;
  * state left behind by one candidate -- a monkeypatched builtin, a
    mutated global -- would leak into the next and silently change results.

A subprocess is NOT a security sandbox. It does not stop a model writing to
your filesystem or opening a socket. For this lab the code comes from a
model you chose, solving a task you generated, so the threat is a bad
program rather than a hostile one. If you point this at untrusted output,
put a container around it.

WHY PASS/FAIL AND NOTHING ELSE
------------------------------
The verifier is an ORACLE: it runs the real tests, so it is right by
construction. That is deliberate and it is the experiment's ceiling, not a
claim about realistic systems -- a deployed harness has a noisy judge. By
making the verifier perfect we measure the MOST a harness could buy, which
makes a negative result meaningful: if a perfect verifier cannot close the
gap to a larger model, a worse one certainly cannot.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

TIMEOUT_S = 10

_RUNNER = '''
import json, sys
src = json.loads(sys.argv[1])
tests = json.loads(sys.argv[2])
scope = {}
try:
    exec(src, scope)
    fn = scope.get("solve")
    if fn is None:
        print(json.dumps({"ok": False, "why": "no solve()"}))
        sys.exit(0)
    for xs, want in tests:
        if fn(list(xs)) != want:
            print(json.dumps({"ok": False, "why": "wrong answer"}))
            sys.exit(0)
    print(json.dumps({"ok": True, "why": ""}))
except Exception as exc:
    print(json.dumps({"ok": False, "why": type(exc).__name__}))
'''


def extract_code(text: str) -> str:
    """
    Pull the function out of a model reply.

    Accepts a fenced block, falls back to the raw text. Returning "" for an
    empty match rather than guessing matters: a lenient extractor that
    invents a candidate turns a model failure into a verifier failure, and
    the arms would differ by extraction luck rather than by capability.
    """
    if "```" in text:
        parts = text.split("```")
        for part in parts[1:]:
            body = part.split("\n", 1)
            block = body[1] if len(body) > 1 and not body[0].strip().startswith("def") else part
            if "def solve" in block:
                return block.split("```")[0]
    return text if "def solve" in text else ""


def verify(code: str, tests: list) -> tuple[bool, str]:
    """True if `code` defines solve() and passes every test."""
    if not code.strip():
        return False, "empty"
    with tempfile.TemporaryDirectory() as td:
        runner = Path(td) / "runner.py"
        runner.write_text(_RUNNER)
        try:
            out = subprocess.run(
                [sys.executable, str(runner), json.dumps(code),
                 json.dumps([[list(xs), want] for xs, want in tests])],
                capture_output=True, text=True, timeout=TIMEOUT_S, cwd=td)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    try:
        res = json.loads(out.stdout.strip() or "{}")
    except json.JSONDecodeError:
        return False, "no output"
    return bool(res.get("ok")), res.get("why", "")
