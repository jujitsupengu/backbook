"""Holds claims 3 and 5 of the people stage contract: no person reaches a file git would take, and a rejected person is not picked again.

Both run the stage through its command line on the leads in the synthetic data folder, with the file directory
standing in for the vendor (synthetic names in tests/fixtures/people-candidates.json) and the people
folder in a temporary place. Nothing is patched.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from expansion_signals.people_records import make_person_id
from expansion_signals.run import main

FIXTURE = Path(__file__).parent / "fixtures" / "people-candidates.json"
LEAD = "lead:northwind_retail:northwind_retail-04:business_model_change"
BEST = make_person_id("file", "fx-bb04-1")  # General Manager, Marketplace: the highest scorer for the champion
NEXT_BEST = make_person_id("file", "fx-bb04-2")  # Head of Seller Operations: the next champion once the best is rejected
REFUSED = 1


def _run(*extra: str) -> int:
    return main(["people", "--vendor", "file", "--candidates", str(FIXTURE), *extra])


def _champion(folder: Path) -> str | None:
    leads = json.loads((folder / "picks.json").read_text())["leads"]
    return next(row["champion"]["person_id"] for row in leads if row["lead_id"] == LEAD)


def _repo_files() -> list[Path]:
    top = Path(subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip())
    listed = subprocess.run(["git", "-C", str(top), "ls-files", "--cached", "--others", "--exclude-standard"], capture_output=True, text=True, check=True).stdout.splitlines()
    synthetic_sources = {FIXTURE, Path(__file__)}  # the fixture holds the made-up names, and this file names two of their ids
    return [top / name for name in listed if (top / name).is_file() and (top / name) not in synthetic_sources]


def test_no_person_reaches_a_published_file(tmp_path, monkeypatch, fixture_data):
    folder = tmp_path / "people"
    monkeypatch.setenv("EXPANSION_PEOPLE", str(folder))
    status = _run()
    persons = json.loads((folder / "persons.json").read_text())
    stored = {value for person in persons for value in (person["first_name"], person["vendor_id"], person["person_id"])}
    leaks = [str(path) for path in _repo_files() for value in stored if value.encode() in path.read_bytes()]

    inside_the_repo = Path(__file__).parent.parent / "config" / "people"  # in the work tree and not ignored
    monkeypatch.setenv("EXPANSION_PEOPLE", str(inside_the_repo))
    refused = _run()

    assert (status, len(stored) > 0, leaks, refused, inside_the_repo.exists()) == (0, True, [], REFUSED, False)


def test_a_rejected_person_is_not_picked_again(tmp_path, monkeypatch, fixture_data):
    folder = tmp_path / "people"
    monkeypatch.setenv("EXPANSION_PEOPLE", str(folder))
    _run()
    first = _champion(folder)

    main(["people", "--verdict", LEAD, "champion", BEST, "wrong"])
    _run()
    second = _champion(folder)
    kept = json.loads((folder / "pick-verdicts.json").read_text())

    assert (first, second, [(row["lead_id"], row["role"], row["person_id"], row["rating"]) for row in kept]) == (BEST, NEXT_BEST, [(LEAD, "champion", BEST, "wrong")])
