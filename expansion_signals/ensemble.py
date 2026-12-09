"""Union one set of runs into data/signals.json. This module is that file's one writer.

  expansion-signals ensemble [--model M] [--set ID] [--allow-incomplete]    reads the run files of that model's newest set, or the set named; writes the union, prints the flips

A signal is the same signal across runs when merchant, paragraph and type are the same; the quote the
model happened to choose does not matter. A flip is a signal that some runs proposed and others did not,
counted only over the runs in which its merchant finished (a failed call is not a vote against).

A set short of runs, or with a merchant in error, does not replace the file unless someone asks for that
by name, because xref and draft follow this file and would shrink or empty the leads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from expansion_signals.paths import data_dir
from expansion_signals.schemas import ExtractionRun, Signal, SignalSet, make_set_id

DEFAULT_MODEL = "claude-sonnet-5-5"  # its files are runs/run-N.json and signals.json; any other model gets its own names
RUNS_IN_A_SET = 5  # the plan's five identical runs; a shorter or failed set cannot decide


def run_dir(model: str) -> Path:
    """The model's folder. A second model's set never shares a path with the first."""
    return data_dir() / "runs" if model == DEFAULT_MODEL else data_dir() / "runs" / model


def signals_path(model: str) -> Path:
    return data_dir() / ("signals.json" if model == DEFAULT_MODEL else f"signals-{model}.json")


def write_records(path: Path, header: dict, key: str, records: list[dict]) -> None:
    """Valid JSON with the header on top and one compact line per record, so a diff and a reader see one record at a time."""
    head = json.dumps(header, ensure_ascii=False, indent=2)[:-2]  # drop the closing brace and newline
    lines = ",\n".join("    " + json.dumps(record, ensure_ascii=False) for record in records)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")  # whole or not at all: a run file cut short by Ctrl-C would stop every set being read
    temp.write_text(f'{head},\n  "{key}": [\n{lines}\n  ]\n}}\n', encoding="utf-8")
    temp.replace(path)


def write_run(path: Path, run: ExtractionRun) -> None:
    body = run.model_dump(mode="json")
    write_records(path, {k: v for k, v in body.items() if k != "accounts"}, "accounts", body["accounts"])


def read_run(path: Path) -> ExtractionRun:
    try:
        return ExtractionRun.model_validate_json(path.read_bytes())
    except ValueError as exc:
        raise ValueError(f"{path} is not a run file: delete it or restore it from git. {exc}") from exc


def read_all_runs() -> dict[Path, ExtractionRun]:
    """Every run file under data/runs. A set is what its files say it is, wherever they are."""
    return {path: read_run(path) for path in (data_dir() / "runs").rglob("run-*.json")}


def read_set(set_id: str) -> list[ExtractionRun]:
    """One set's runs, in run order."""
    runs = sorted((run for run in read_all_runs().values() if run.set_id == set_id), key=lambda run: int(run.run_id.split("-")[1]))
    if len({run.run_id for run in runs}) != len(runs):
        raise ValueError(f"two files hold the same run of {set_id}: keep one")
    return runs


def set_is_labelled(set_id: str) -> bool:
    """False when a run of the set was made with --unlabelled: nobody labelled that company, so its counts are unmeasured."""
    return all(run.labelled for run in read_set(set_id))


def set_id_for(model: str, prompt_version: str) -> str:
    """The id this model and prompt's runs carry, since the service can name a dated model; else the id they will carry."""
    ids = {run.set_id for run in read_all_runs().values() if run.prompt_version == prompt_version and run.model.startswith(model)}
    return min(ids) if ids else make_set_id(model, prompt_version)


def newest_set(model: str) -> list[ExtractionRun]:
    """The runs of the set this model ran last. The service can name a dated model, so the name is matched from its start."""
    runs = [run for run in read_all_runs().values() if run.model.startswith(model)]
    return read_set(max(runs, key=lambda run: run.started_at).set_id) if runs else []


def set_folder(model: str, set_id: str) -> Path:
    """Where a set's files go: with its own runs if it has any, else the model's folder while no set is there, else a folder of
    its own, so a re-run after a prompt fix overwrites nothing and needs nothing moved."""
    for path, run in read_all_runs().items():
        if run.set_id == set_id:
            return path.parent
    folder = run_dir(model)
    return folder / set_id.split("@")[1] if any(folder.glob("run-*.json")) else folder


def is_flip(signal: Signal) -> bool:
    return len(signal.runs_present) < len(signal.runs_finished)


def union(runs: list[ExtractionRun]) -> SignalSet:
    """One row per signal identity, from the first run that proposed it, with where it was present."""
    if not runs:
        raise ValueError("a union needs at least one run")
    if len({run.set_id for run in runs}) != 1:
        raise ValueError(f"these runs are not one set: {sorted({run.set_id for run in runs})}; delete the run files and run the set again")
    finished = {
        run.run_id: {account.account_id for account in run.accounts if account.model_error is None} for run in runs
    }
    first: dict[str, Signal] = {}
    present: dict[str, list[str]] = {}
    for run in runs:
        for account in run.accounts:
            for signal in account.signals:
                first.setdefault(signal.signal_id, signal)
                present.setdefault(signal.signal_id, []).append(run.run_id)
    signals = [
        Signal.model_validate(
            {
                **signal.model_dump(),
                "runs_present": present[signal_id],
                "runs_finished": [run.run_id for run in runs if signal.account_id in finished[run.run_id]],
            }
        )
        for signal_id, signal in first.items()
    ]
    return SignalSet(set_id=runs[0].set_id, run_ids=[run.run_id for run in runs], complete=len(runs) == RUNS_IN_A_SET and all(run.complete for run in runs), signals=signals)


def write_set(model: str, runs: list[ExtractionRun], allow_incomplete: bool = False) -> SignalSet:
    merged = union(runs)
    if not allow_incomplete and not merged.complete:
        raise ValueError(
            f"the set is incomplete ({len(runs)} of {RUNS_IN_A_SET} runs, or a merchant in error); "
            f"run `expansion-signals extract` again, which keeps what was answered, or accept this set with `expansion-signals ensemble --model {model} --set {merged.set_id} --allow-incomplete`"
        )
    body = merged.model_dump(mode="json")
    write_records(signals_path(model), {k: v for k, v in body.items() if k != "signals"}, "signals", body["signals"])
    return merged


def flip_line(merged: SignalSet) -> str:
    flips = [signal for signal in merged.signals if is_flip(signal)]
    by_tier = {tier: sum(1 for signal in flips if signal.tier == tier) for tier in (1, 2)}
    return (
        f"{len(merged.signals)} distinct signals over {len(merged.run_ids)} runs; "
        f"flips: tier one {by_tier[1]}, tier two {by_tier[2]}; set complete: {merged.complete}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="expansion-signals ensemble")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--set", help="a set by its id, when the newest is not the one wanted")
    parser.add_argument("--allow-incomplete", action="store_true", help="write the union of a set short of runs or with a merchant in error")
    args = parser.parse_args(argv or [])
    try:
        if args.set and not args.set.startswith(args.model):
            raise ValueError(f"{args.set} is not a set of {args.model}: name its model with --model")
        runs = read_set(args.set) if args.set else newest_set(args.model)
        if not runs:
            print(f"no run files for {args.model} under {data_dir() / 'runs'}", file=sys.stderr)
            return 1
        print(flip_line(write_set(args.model, runs, args.allow_incomplete)))
    except ValueError as exc:
        print(f"{signals_path(args.model).name} not changed: {exc}", file=sys.stderr)
        return 1
    return 0
