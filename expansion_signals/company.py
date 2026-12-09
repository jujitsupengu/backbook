"""expansion-signals company DOMAIN: one command from a company's domain to its review page, for a company folder of its own.

  EXPANSION_HOME=~/leads/globex expansion-signals company globex.example --max-usd 1
      reads the company's pages, proposes a profile and signal list, and stops for a person to read data/profile.json
  EXPANSION_HOME=~/leads/globex expansion-signals company globex.example --max-usd 1 --confirm
      confirms that list, then: customers, sources, fetch, items, extract --unlabelled, ensemble, xref, draft, exhibit

Each stage runs as its own process, so a stage after --confirm reads the confirmed signal list. --max-usd is each paid
stage's cap. A stage that stops ends the command with its name; running the same command again resumes, because every
stage keeps what it has paid for or fetched.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

from expansion_signals.paths import ROOT, config_dir, data_dir, home

SEEDED = ("taxonomy.md", "vendor.json", "judge-guide.md", "eval-card-template.md", "role-map.json")  # what every stage's imports read


def stage(*argv: str) -> int:
    env = {key: value for key, value in os.environ.items() if key != "EXPANSION_DATA"} | {"EXPANSION_HOME": str(home())}
    print(f"--- expansion-signals {' '.join(argv)}", flush=True)
    return subprocess.run([sys.executable, "-m", "expansion_signals.run", *argv], env=env).returncode


def seed() -> None:
    """A new folder starts from the example's files, so every module can be imported; --confirm replaces the signal list and the vendor."""
    config_dir().mkdir(parents=True, exist_ok=True)
    for name in SEEDED:
        if not (config_dir() / name).exists():
            shutil.copy(ROOT / "config" / name, config_dir() / name)
    (home() / "exhibit").mkdir(parents=True, exist_ok=True)
    if not (home() / "exhibit" / "index.html").exists():
        shutil.copy(ROOT / "exhibit" / "index.html", home() / "exhibit" / "index.html")
    data_dir().mkdir(parents=True, exist_ok=True)


def confirmed() -> bool:
    path = data_dir() / "profile.json"
    return path.exists() and '"confirmed": true' in path.read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="expansion-signals company")
    parser.add_argument("domain")
    parser.add_argument("--max-usd", required=True)
    parser.add_argument("--confirm", action="store_true", help="a person has read data/profile.json and confirms its signal list")
    parser.add_argument("--customers", default="25")
    args = parser.parse_args(argv or [])
    if home().resolve() == ROOT.resolve() or "EXPANSION_DATA" in os.environ:
        print("company refused: set EXPANSION_HOME to a folder for this company (not this repository), and leave EXPANSION_DATA unset", file=sys.stderr)
        return 2
    seed()
    cap = ("--max-usd", args.max_usd)
    if not (data_dir() / "profile.json").exists() and (status := stage("profile", args.domain, *cap)):
        return status
    if not confirmed():
        if not args.confirm:
            print(f"Read {data_dir() / 'profile.json'}, edit it if needed, then run this command again with --confirm.")
            return 0
        if status := stage("profile", "--confirm"):
            return status
    steps = [
        ("customers", args.domain, *cap) if not (data_dir() / "customers.json").exists() else None,
        ("sources", "--max", args.customers, *cap),
        ("fetch",),
        ("items",),
        ("extract", "--unlabelled", *cap),
        ("ensemble",),
        ("xref", "--signals"),
        ("draft", *cap),
        ("exhibit",),
    ]
    for step in filter(None, steps):
        if (status := stage(*step)) and step[0] == "draft" and json.loads((data_dir() / "leads.json").read_text(encoding="utf-8")) == []:
            continue  # no customer announced anything that passed: 0 leads is a result, and the page says so
        if status:
            print(f"company stopped at {step[0]} (exit {status}); run the same command again to resume", file=sys.stderr)
            return status
    print(f"done: open {home() / 'exhibit' / 'index.html'}")
    return 0
