"""The suite's one build step: data.json is generated and gitignored, so a fresh checkout (a fab job) has none and every
test that reads it errored instead of testing anything. ensure() builds it once per process, the way the README's test
command does (`python3 build.py` first), and reports whether it is there.

A test that needs the build calls ensure() and skips with the build's own last lines when it could not run; a test whose
whole subject is the build (tests/test_export.py's test_repo_builds_for_the_gate) asserts on it instead, so a broken
build is still a failure and never hides behind a skip."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data.json')

_state = {}


def ensure():
    """(built, log): build data.json if it is missing. The build runs at most once per process; log is its last lines."""
    if 'built' not in _state:
        if os.path.exists(DATA):
            _state.update(built=True, log='')
        else:
            p = subprocess.run([sys.executable, 'build.py'], cwd=ROOT, capture_output=True, text=True)
            _state.update(built=p.returncode == 0 and os.path.exists(DATA), log=(p.stdout + p.stderr)[-800:])
    return _state['built'], _state['log']
