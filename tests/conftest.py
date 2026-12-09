"""A synthetic company, written once by the real stages with a scripted model (tests/fixtures/data), copied per test."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

FIXTURE_DATA = Path(__file__).parent / "fixtures" / "data"


@pytest.fixture
def fixture_data(tmp_path: Path, monkeypatch) -> Path:
    """A private copy of the synthetic data folder, named by EXPANSION_DATA. Coverage reads are re-dated to now, in the table and in the crossrefs made from it: a monthly read goes stale."""
    folder = tmp_path / "data"
    shutil.copytree(FIXTURE_DATA, folder)
    now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    for name, field in (("coverage.json", "fetched_at"), ("crossrefs.json", "coverage_fetched_at")):  # crossrefs name the read they were made from
        rows = json.loads((folder / name).read_text())
        for row in rows:
            if row.get(field):
                row[field] = now
        (folder / name).write_text(json.dumps(rows, indent=1) + "\n")
    monkeypatch.setenv("EXPANSION_DATA", str(folder))
    return folder
