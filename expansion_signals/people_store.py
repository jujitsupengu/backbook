"""Where people are written: one private folder, and the refusal to use any other.

The folder is $EXPANSION_PEOPLE, else data/people. It is private when it sits outside every git work tree,
or inside one with the folder ignored and nothing in it tracked. Anything else raises PeopleDirNotPrivate
before a name is written, so a stage run can never put a person where a commit or a bundle would take them.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from pydantic import TypeAdapter

from expansion_signals.paths import data_dir
from expansion_signals.people_records import PickVerdict, PicksFile, Person, SavedSearch


class PeopleDirNotPrivate(Exception):
    """The people folder is somewhere git would track, so the stage refuses to write a name into it."""


def people_dir() -> Path:
    """The folder named by EXPANSION_PEOPLE, else data/people beside the other data."""
    return Path(os.environ.get("EXPANSION_PEOPLE") or data_dir() / "people")


def _git(folder: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, check=False)


def ensure_private(folder: Path | None = None) -> Path:
    """The folder, once it is shown private; PeopleDirNotPrivate otherwise."""
    folder = (folder or people_dir()).resolve()
    nearest = folder
    while not nearest.exists() and nearest != nearest.parent:
        nearest = nearest.parent
    if _git(nearest, "rev-parse", "--show-toplevel").returncode != 0:
        return folder  # outside every work tree: git cannot take what it cannot see
    for name in ("persons.json", "picks.json", "pick-verdicts.json", "searches/x.json"):
        if _git(nearest, "check-ignore", "-q", "--no-index", str(folder / name)).returncode != 0:
            raise PeopleDirNotPrivate(f"{folder} is inside a git work tree and {name} there is not ignored; point EXPANSION_PEOPLE outside the repo or ignore the folder")
    if folder.exists() and _git(folder, "ls-files", "--", ".").stdout.strip():
        raise PeopleDirNotPrivate(f"{folder} holds files git tracks")
    return folder


def _write(path: Path, text: str) -> None:
    """Whole or not at all: a run cut short never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def read_persons(folder: Path) -> list[Person]:
    path = folder / "persons.json"
    return TypeAdapter(list[Person]).validate_json(path.read_bytes()) if path.exists() else []


def write_persons(folder: Path, persons: list[Person]) -> None:
    body = [person.model_dump(mode="json") for person in sorted(persons, key=lambda p: p.person_id)]
    _write(folder / "persons.json", json.dumps(body, indent=2, ensure_ascii=False) + "\n")


def read_picks(folder: Path) -> PicksFile | None:
    path = folder / "picks.json"
    return PicksFile.model_validate_json(path.read_bytes()) if path.exists() else None


def write_picks(folder: Path, picks: PicksFile) -> None:
    _write(folder / "picks.json", json.dumps(picks.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n")


def read_pick_verdicts(folder: Path) -> list[PickVerdict]:
    path = folder / "pick-verdicts.json"
    return TypeAdapter(list[PickVerdict]).validate_json(path.read_bytes()) if path.exists() else []


def write_pick_verdicts(folder: Path, verdicts: list[PickVerdict]) -> None:
    body = [v.model_dump(mode="json") for v in sorted(verdicts, key=lambda v: (v.lead_id, v.role, v.person_id))]
    _write(folder / "pick-verdicts.json", json.dumps(body, indent=2, ensure_ascii=False) + "\n")


def read_removed(folder: Path) -> set[str]:
    """person_ids a person typed into removed.json to take someone out for good. No file means nobody."""
    path = folder / "removed.json"
    return set(TypeAdapter(list[str]).validate_json(path.read_bytes())) if path.exists() else set()


def search_path(folder: Path, lead_id: str) -> Path:
    return folder / "searches" / f"{lead_id.replace(':', '_')}.json"


def read_search(folder: Path, lead_id: str) -> SavedSearch | None:
    path = search_path(folder, lead_id)
    return SavedSearch.model_validate_json(path.read_bytes()) if path.exists() else None


def write_search(folder: Path, search: SavedSearch) -> None:
    _write(search_path(folder, search.lead_id), json.dumps(search.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n")
