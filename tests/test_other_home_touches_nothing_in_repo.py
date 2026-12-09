"""A run under another EXPANSION_HOME writes into that folder and changes nothing under this repo's own.

Claim: after the offline stages run with EXPANSION_HOME set to a copy of the synthetic company, every file in the repo's
config, data, exhibit and evals folders is byte-for-byte what it was (a folder that did not exist still does not), and
the files the stages regenerate are in the copy.
Fails when any stage builds a path from the repo folder instead of asking expansion_signals.paths.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from expansion_signals.paths import ROOT

FOLDERS = ("config", "data", "exhibit", "evals")
STAGES = (["xref", "--signals"], ["eval"], ["exhibit"])
REGENERATED = ("data/crossrefs.json", "data/eval-report.json", "data/eval-report.md", "exhibit/data.js", "evals/expansion_signals/card.md")


def hashes(folder: Path) -> dict[str, str]:
    if not folder.exists():
        return {}
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(folder.rglob("*")) if path.is_file()}


def test_other_home_touches_nothing_in_repo(tmp_path: Path, fixture_data: Path):
    home = tmp_path / "company"
    for name in ("config", "exhibit"):
        shutil.copytree(ROOT / name, home / name)
    shutil.copytree(fixture_data, home / "data")
    (home / "data" / "crossrefs.json").unlink()  # the xref stage writes it again
    (home / "evals" / "expansion_signals").mkdir(parents=True)
    assert not [name for name in REGENERATED if (home / name).exists()]  # a stage that wrote nowhere would leave these missing
    before = {name: hashes(ROOT / name) for name in FOLDERS}
    env = {key: value for key, value in os.environ.items() if key != "EXPANSION_DATA"} | {"EXPANSION_HOME": str(home)}
    for stage in STAGES:
        done = subprocess.run([sys.executable, "-m", "expansion_signals.run", *stage], cwd=ROOT, env=env, capture_output=True, text=True)
        assert done.returncode == 0, (stage, done.stderr)
    assert {name: hashes(ROOT / name) for name in FOLDERS} == before
    assert [name for name in REGENERATED if not (home / name).exists()] == []
