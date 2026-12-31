"""Set up this checkout only. Safe to run again from any working directory."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv


ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
BIN = VENV / ("Scripts" if os.name == "nt" else "bin")
PYTHON = BIN / ("python.exe" if os.name == "nt" else "python")
PROBE = """
from pathlib import Path
import sys, ysm_engine
raise SystemExit(Path(ysm_engine.__file__).resolve() != Path(sys.argv[1]))
"""


def ready(env):
    # Isolated mode prevents the source in the current directory masking a
    # missing editable install, e.g. after a workspace has been moved.
    suffix = ".exe" if os.name == "nt" else ""
    if not all((BIN / ("ysm-" + name + suffix)).is_file() for name in
               ("analyze", "render", "viewer", "validate", "check", "check-clip", "proportions", "package", "export-bbmodel")):
        return False
    return subprocess.run(
        [PYTHON, "-I", "-c", PROBE, ROOT / "ysm_engine" / "__init__.py"],
        cwd=ROOT, env=env, stderr=subprocess.DEVNULL,
    ).returncode == 0


def main():
    if sys.version_info < (3, 9):
        raise SystemExit("YSM requires Python 3.9 or later.")
    for path in ("AGENTS.md", "prompts/AGENT_GUIDE.md", "tests/test_pipeline.py",
                 ".agents/skills/ysm-model/SKILL.md", ".agents/skills/ysm-concept/SKILL.md"):
        if not (ROOT / path).is_file():
            raise SystemExit(f"Incomplete checkout: missing {path}. Include hidden directories.")

    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "YSM_FALLBACK"):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    if VENV.exists() and not (VENV / "pyvenv.cfg").is_file():
        raise SystemExit(f"Not a virtual environment. Leaving {VENV} untouched.")
    if not PYTHON.is_file():
        venv.create(VENV, with_pip=True)
    if not ready(env):
        # setuptools interprets braces in some Windows sandbox temp paths as
        # format fields. Keep build scratch space local to this installation.
        with tempfile.TemporaryDirectory(dir=VENV) as tmp:
            subprocess.run([PYTHON, "-I", "-X", "utf8", "-m", "pip",
                            "--disable-pip-version-check", "install", "-e", "."],
                           cwd=ROOT, env=dict(env, TMPDIR=tmp, TEMP=tmp, TMP=tmp),
                           check=True)
        if not ready(env):
            raise SystemExit("Check the editable install and CLI tools in .venv.")
    subprocess.run([PYTHON, "-m", "unittest", "discover", "-s", "tests"],
                   cwd=ROOT, env=env, check=True)
    print(f"YSM ready: {ROOT}\nPython: {PYTHON}\nSkills: ysm-concept, ysm-model")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode)
