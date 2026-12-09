"""The blind labels: read them, say what is missing, count them.

  expansion-signals labels    prints the take, decline and unsure counts and any unlabelled ids
"""

from __future__ import annotations

import hashlib
import sys
from collections import Counter
from pathlib import Path
from typing import get_args

from pydantic import TypeAdapter

from expansion_signals.paths import data_dir
from expansion_signals.schemas import Item, Label

DECISIONS: tuple[str, ...] = get_args(Label.model_fields["decision"].annotation)


def labels_path() -> Path:
    return data_dir() / "labels.json"


def pool_record_path() -> Path:
    """The hash of the item pool the labels were made on. Ids are numbered by position, so a re-cut
    pool can put different text under the same id, and only this shows it."""
    return data_dir() / "labels-pool.sha256"


def pool_sha256() -> str:
    return hashlib.sha256((data_dir() / "items.json").read_bytes()).hexdigest()


def pool_changed() -> bool:
    """True when labels were made on a pool other than today's."""
    record = pool_record_path()
    return record.exists() and record.read_text(encoding="utf-8").strip() != pool_sha256()


def read_items() -> list[Item]:
    return TypeAdapter(list[Item]).validate_json((data_dir() / "items.json").read_bytes())


def read_labels() -> list[Label]:
    """The saved labels. No file yet means none."""
    path = labels_path()
    return TypeAdapter(list[Label]).validate_json(path.read_bytes()) if path.exists() else []


def rule_labels_path() -> Path:
    """the labeller's second read of the held-out paragraphs, against config/rules.md. Made after the runs, so it never replaces labels.json."""
    return data_dir() / "rule-labels.json"


def read_rule_labels() -> list[Label]:
    path = rule_labels_path()
    return TypeAdapter(list[Label]).validate_json(path.read_bytes()) if path.exists() else []


def unlabelled(items: list[Item], labels: list[Label]) -> list[str]:
    done = {label.item_id for label in labels}
    return [item.item_id for item in items if item.item_id not in done]


def not_in_pool(items: list[Item], labels: list[Label]) -> list[str]:
    pool = {item.item_id for item in items}
    return [label.item_id for label in labels if label.item_id not in pool]


def problems(items: list[Item], labels: list[Label]) -> list[str]:
    """Why these labels cannot be scored against, one line each. Empty means they can."""
    ids = [label.item_id for label in labels]
    lines = [f"unlabelled: {item_id}" for item_id in unlabelled(items, labels)]
    lines += [f"labelled but not in the pool: {item_id}" for item_id in not_in_pool(items, labels)]
    lines += [f"labelled twice: {item_id}" for item_id, count in Counter(ids).items() if count > 1]
    if labels and not pool_record_path().exists():
        lines.append(f"no record of which pool the labels were made on: {pool_record_path().name}")
    elif labels and pool_changed():
        lines.append("the item pool changed after labelling, so an id may now hold different text")
    return lines


def counts_line(labels: list[Label]) -> str:
    counts = Counter(label.decision for label in labels)
    return ", ".join(f"{decision} {counts[decision]}" for decision in DECISIONS)


def main(argv: list[str] | None = None) -> int:
    items, labels = read_items(), read_labels()
    print(f"{len(items) - len(unlabelled(items, labels))} of {len(items)} items labelled: {counts_line(labels)}")
    if labels:
        times = [label.labelled_at for label in labels]
        print(f"first to last label: {(max(times) - min(times)).total_seconds() / 60:.1f} minutes")
    found = problems(items, labels)
    for line in found:
        print(line, file=sys.stderr)
    return 1 if found else 0
