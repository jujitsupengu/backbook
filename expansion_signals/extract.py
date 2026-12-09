"""Extract signals: one model call per merchant, the quote guard on every answer, five runs.

  expansion-signals extract [--model M] [--max-usd CAP] [--dry-run]
  expansion-signals extract --only ACCOUNT --out FILE --max-usd CAP     one merchant, one run, written to FILE only

The refusal gate comes first and is unchanged: the labels are what the model is scored against, so
nothing is called until every pooled item is labelled. The model sees item texts only: each quote
is checked against that item's own text. A merchant with no pooled items gets its reason from code and
no call. A run's file is rewritten after each answer, so a kill loses at most the call in flight. Run again
with the same prompt, it keeps every finished run and every answer in a stopped one, so it pays only for what is
missing. Key: read from ANTHROPIC_API_KEY by the SDK, never printed or written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import anthropic
from pydantic import TypeAdapter

from expansion_signals.ensemble import DEFAULT_MODEL, RUNS_IN_A_SET, flip_line, read_set, set_folder, set_id_for, signals_path, write_run, write_set
from expansion_signals.fetch import NEWS_KINDS
from expansion_signals.guard import judge_signal, to_signal
from expansion_signals.items import MAX_PER_ACCOUNT, MIN_CHARS
from expansion_signals.labels import counts_line, labels_path, problems, read_items, read_labels
from expansion_signals.paths import ROOT, data_dir
from expansion_signals.probe import WINDOW_DAYS
from expansion_signals.schemas import (
    TAXONOMY,
    Account,
    AccountRun,
    Extraction,
    ExtractionRun,
    Item,
    TokenUsage,
    make_set_id,
    positive_cap,
)
from expansion_signals.vendor import VENDOR

REFUSED = 3  # not the 2 of an unknown subcommand


def refusal() -> list[str]:
    """What stops a run, one line each. Empty means every pooled item has a label."""
    try:
        items, labels = read_items(), read_labels()
    except (OSError, ValueError) as exc:
        return [f"cannot read the item pool or {labels_path().name}: {exc}"]
    if not items:
        return ["the item pool is empty"]
    return problems(items, labels)


def main(argv: list[str] | None = None) -> int:
    argv = argv or []
    if "--unlabelled" in argv:  # a new company: nothing is labelled, so nothing it finds is scored, and the run says so
        if labels_path().exists():
            print(f"extract refused, no model was called: {labels_path().name} exists, so this company is measured; run without --unlabelled", file=sys.stderr)
            return REFUSED
        print("no labels: every count that needs one will read unmeasured")
        return run_all(argv)
    if stops := refusal():
        print("extract refused, no model was called:", *stops, sep="\n", file=sys.stderr)
        return REFUSED

    print(f"labels complete: {counts_line(read_labels())}")
    return run_all(argv)


# ---- the extractor, below the gate ----

MAX_TOKENS = 8000  # thinking counts against this; five paragraphs and a short answer use about a tenth
EFFORT = "high"  # Sonnet 5.5's default, written down so the run records it; sent the same to any model, and Opus 5.5's default is medium
MAX_RETRIES = 2  # the SDK's own retries on a lost connection, 408, 409, 429 and 5xx; after them a failure is the merchant's model_error
PRICE_PER_MTOK = {  # US dollars per million tokens, input then output; the cap refuses a model not listed
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
}

SYSTEM = f"""You read numbered paragraphs from one merchant's public press pages and decide which of them, if any, are sales signals for an account manager at {VENDOR.what_it_is}.

A signal is a public, dated announcement by a merchant already signed that opens a sales conversation. Use only the signal types below. Apply the disqualifiers first: a yes to any one throws the paragraph out, even if it looks like a signal.

{{taxonomy}}

How to answer:
- Use only the text of the paragraphs you are given. Use nothing you know about the merchant from elsewhere.
- Flag a paragraph only if it meets the "It counts when" condition of one signal type as written.
- For each signal give: item_id (the paragraph's id, for example tailspin_rides-01); signal_type (one name from the table); quote (one sentence copied word for word from that paragraph, with no changes to wording or order and no ellipses); reason (why this is that type, naming the paragraph id and the condition it meets); confidence (low, medium or high).
- A paragraph may carry two signals only if it separately meets the condition of two types.
- If no paragraph is a signal, return an empty list and write none_reason: one or two sentences saying why, naming the paragraph ids you ruled out."""

USER = """Paragraphs from one merchant's public pages. Each is headed by its id and date.

{paragraphs}"""


def taxonomy_text() -> str:
    """the labeller's signal types and disqualifiers, word for word: the part of the signal list before the ideal customer table."""
    text = TAXONOMY.read_text(encoding="utf-8")
    return text[text.index("## Signal types") : text.index("## Ideal customer")].strip()


def system_prompt() -> str:
    return SYSTEM.format(taxonomy=taxonomy_text())


def prompt_version() -> str:
    """sha256 of everything the model is told that does not depend on the merchant: the system text, the user template, the answer shape."""
    text = "\n".join([system_prompt(), USER, json.dumps(Extraction.model_json_schema(), sort_keys=True)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def paragraphs_text(items: list[Item]) -> str:
    return "\n\n".join(f"[{item.item_id}] (dated {item.date_hint})\n{item.text}" for item in items)


def knobs() -> dict[str, int | float | str]:
    return {
        "window_days": WINDOW_DAYS,
        "min_chars": MIN_CHARS,
        "max_per_account": MAX_PER_ACCOUNT,
        "max_tokens": MAX_TOKENS,
        "effort": EFFORT,
        "max_retries": MAX_RETRIES,
    }


def _git(*args: str) -> str | None:
    """None when this copy has no git, as the unpacked zip has none. Any other failure stops the run, so a broken repo cannot pass for a clean tree."""
    try:
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"})
    except OSError:
        return None
    if done.returncode and "not a git repository" in done.stderr:
        return None
    done.check_returncode()
    return done.stdout.strip()


def code_commit() -> str:
    return _git("rev-parse", "HEAD") or "none: an unpacked copy with no git"


def tree_is_dirty() -> bool:
    return bool(_git("status", "--porcelain", "--untracked-files=no", "--", "."))


def fetched_ok() -> set[str]:
    """Merchants whose latest read of a news page worked, by the rule in fetch.py. A merchant with none has no data, which is not the same as no signal."""
    path = data_dir() / "fetch-log.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    latest = {(r["account_id"], r["url"]): r for r in sorted(rows, key=lambda r: r["fetched_at"])}  # the log is append-only
    return {r["account_id"] for r in latest.values() if r["kind"] in NEWS_KINDS and r["status"] == 200 and r["bytes"]}


def kept_accounts() -> list[Account]:
    return [a for a in TypeAdapter(list[Account]).validate_json((data_dir() / "accounts.json").read_bytes()) if a.kept]


class Spend:
    """Running cost of this command. The cap is checked before every call."""

    def __init__(self, model: str, cap: float):
        self.prices, self.cap, self.dollars = PRICE_PER_MTOK[model], cap, 0.0

    def add(self, usage: TokenUsage) -> None:
        self.dollars += (usage.input_tokens * self.prices[0] + usage.output_tokens * self.prices[1]) / 1e6

    def exhausted(self) -> bool:
        return self.dollars >= self.cap


def call_model(client, model: str, items: list[Item], system: str | None = None) -> tuple[Extraction | None, str | None, TokenUsage | None, str | None]:
    """One merchant's one call. Returns (answer, model_error, usage, model the service reported, if it answered).

    The answer is parsed here, after stop_reason is read, so a refused or cut-off answer still has its
    usage counted against the cap.
    """
    try:
        response = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system or system_prompt(),
            messages=[{"role": "user", "content": USER.format(paragraphs=paragraphs_text(items))}],
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": anthropic.transform_schema(Extraction)}},
        )
    except (anthropic.AuthenticationError, anthropic.BadRequestError, anthropic.PermissionDeniedError, anthropic.NotFoundError):
        raise  # every merchant would fail the same way, a used-up spending limit among them: stop the run
    except anthropic.APIError as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:200]}", None, None
    usage = TokenUsage(input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens)
    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None)
        return None, f"refused (category {category})", usage, response.model
    if response.stop_reason == "max_tokens":
        return None, f"cut off at max_tokens {MAX_TOKENS}", usage, response.model
    text = next((block.text for block in response.content if block.type == "text"), "")
    try:
        return Extraction.model_validate_json(text), None, usage, response.model
    except ValueError as exc:
        return None, f"answer did not fit the shape: {str(exc)[:200]}", usage, response.model


def run_account(client, model, run_id, account_id, items, spend, run_dropped, models_seen, system: str | None = None) -> AccountRun:
    answer, error, usage, reported = call_model(client, model, items, system)
    if reported:
        models_seen.add(reported)
    if usage:
        spend.add(usage)
    if error:
        return AccountRun(account_id=account_id, model_error=error, usage=usage)
    by_id = {item.item_id: item for item in items}
    kept, dropped, seen, dropped_why = [], 0, set(), Counter()
    for proposed in answer.signals:
        why = judge_signal(proposed, by_id.get(proposed.item_id))
        if why:
            dropped += 1
            dropped_why[why] += 1
            continue
        signal = to_signal(proposed, by_id[proposed.item_id], run_id)
        if signal.signal_id not in seen:  # the same paragraph and type twice in one answer is one signal
            seen.add(signal.signal_id)
            kept.append(signal)
    run_dropped.update(dropped_why)
    if kept:
        return AccountRun(account_id=account_id, signals=kept, dropped=dropped, usage=usage)
    reasons = ", ".join(f"{n} {why}" for why, n in dropped_why.items())
    said = answer.none_reason or "the model returned no signals and gave no reason"
    note = f"the model proposed {dropped} signal(s) and the guard dropped all ({reasons}); the model said: {said}" if dropped else said
    return AccountRun(account_id=account_id, none_reason=note, dropped=dropped, usage=usage)


def inside_data_folder(path: Path) -> bool:
    """By samefile, not by name: this disk ignores case, so DATA/signals.json is data/signals.json."""
    target = path.resolve()
    return any(parent.exists() and parent.samefile(data_dir()) for parent in (target, *target.parents))


def unusable_model(reported: set[str], asked_for: str, set_model: str | None) -> str | None:
    """Why an answer cannot join this set. A set's id is its model, so a name outside the one asked for could not be found on a
    resume, and a different name from the set's would split it; either way each try would pay again. A dated name of the same model is fine."""
    for name in sorted(reported):
        if not name.startswith(asked_for):
            return f"the service answered as {name}, and this run asked for {asked_for}"
        if set_model and name != set_model:
            return f"the service answered as {name}, and this set is {set_model}: to start the set on the new model, delete its run files"
    return None


def no_call_finished(results: list[AccountRun]) -> bool:
    """Every call tried failed, so nothing here came from the model. A run that needed no call is not this."""
    return any(r.model_error for r in results) and not any(r.usage for r in results)


def parse_args(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="expansion-signals extract")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--only", help="one merchant, one run, written to --out only")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--unlabelled", action="store_true", help="a company with no labels: the runs are stamped labelled false")
    return parser.parse_args(args)


def run_all(argv: list[str]) -> int:
    args = parse_args(argv)
    model, only, out, cap = args.model, args.only, args.out, args.max_usd
    runs = 1 if only else RUNS_IN_A_SET
    accounts = [a for a in kept_accounts() if only in (None, a.account_id)]
    if not accounts:
        print(f"no kept merchant named {only!r}", file=sys.stderr)
        return 2
    if bool(only) != bool(out):
        print("--only and --out go together: one trial run, written to FILE; it never writes the set's run files", file=sys.stderr)
        return 2
    if only and (out.is_dir() or inside_data_folder(out)):
        print(f"--out must be a file outside {data_dir().resolve()}: a trial run must not replace a data file", file=sys.stderr)
        return 2
    items = read_items()
    pooled = {a.account_id: [i for i in items if i.account_id == a.account_id] for a in accounts}
    fetched = fetched_ok()
    calls = sum(1 for a in accounts if a.account_id in fetched and pooled[a.account_id]) * runs
    print(f"model {model}; {len(accounts)} merchants, {runs} run(s), {calls} calls; prompt_version {prompt_version()[:12]}")
    if args.dry_run:
        print(f"--- system prompt ---\n{system_prompt()}")
        return 0
    if model not in PRICE_PER_MTOK or cap is None or not positive_cap(cap):
        print(f"a paid run needs a positive --max-usd CAP and a model in {sorted(PRICE_PER_MTOK)}", file=sys.stderr)
        return 2
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set for this command", file=sys.stderr)
        return 2
    if not only and tree_is_dirty():
        print("tracked files are modified: commit them first, so code_commit says what ran", file=sys.stderr)
        return 2
    version, labels_sha = prompt_version(), hashlib.sha256(b"" if args.unlabelled else labels_path().read_bytes()).hexdigest()
    try:
        set_id = set_id_for(model, version)
        held = [] if only else read_set(set_id)  # the same prompt and model, so only what is missing is called
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    finished, unfinished = {run.run_id: run for run in held if run.complete}, {run.run_id: run for run in held if not run.complete}
    if len(finished) == runs and not only:
        print(f"{set_id} has finished, and a finished run is written once: change the prompt, or delete its run files", file=sys.stderr)
        return 2
    if other_labels := [run.run_id for run in held if run.labels_sha256 != labels_sha]:
        print(f"{other_labels} of {set_id} were made on other labels: delete those run files first", file=sys.stderr)
        return 2
    folder = set_folder(model, set_id) if not only else None

    spend, client = Spend(model, cap), anthropic.Anthropic(max_retries=MAX_RETRIES)
    commit = code_commit()
    written, capped, stopped = [], False, None

    def run_record(run_id: str, started: datetime, reported_model: str, results: list[AccountRun]) -> ExtractionRun:
        return ExtractionRun(
            run_id=run_id, started_at=started, model=reported_model, prompt_version=version,
            set_id=make_set_id(reported_model, version), code_commit=commit, knobs=knobs(),
            labels_sha256=labels_sha, labelled=not args.unlabelled, complete=all(r.model_error is None for r in results), accounts=results,
        )

    for n in range(1, runs + 1):
        run_id, dropped_why, models_seen = f"run-{n}", Counter(), set()
        if run_id in finished:
            written.append(finished[run_id])
            print(f"{run_id}: already finished, kept")
            continue
        stopped_before = unfinished.get(run_id)
        started = stopped_before.started_at if stopped_before else datetime.now(timezone.utc)
        paid = {r.account_id: r for r in stopped_before.accounts if r.usage and r.model_error is None} if stopped_before else {}
        set_model = stopped_before.model if stopped_before else written[-1].model if written else None
        path = folder / f"{run_id}.json" if not only else out
        results = []
        for account in accounts:
            if account.account_id in paid:
                results.append(paid[account.account_id])
            elif account.account_id not in fetched:
                results.append(AccountRun(account_id=account.account_id, no_data=True))
            elif not pooled[account.account_id]:
                reason = f"no paragraph reached the item pool: none over {MIN_CHARS} characters, dated in the last {WINDOW_DAYS} days and matching a signal keyword"
                results.append(AccountRun(account_id=account.account_id, none_reason=reason))
            elif stopped:
                results.append(AccountRun(account_id=account.account_id, model_error=f"not called, {stopped}"))
            elif spend.exhausted():  # the paid answers so far are kept; this merchant is marked, not called
                capped = True
                results.append(AccountRun(account_id=account.account_id, model_error=f"spend cap ${cap:.2f} reached before this call"))
            else:
                try:
                    results.append(run_account(client, model, run_id, account.account_id, pooled[account.account_id], spend, dropped_why, models_seen))
                except anthropic.APIStatusError as exc:  # as at the cap: what was paid for is kept and the rest is marked
                    stopped = f"run stopped: {exc.message[:300]}"
                    results.append(AccountRun(account_id=account.account_id, model_error=stopped))
                    continue
                if why := unusable_model(models_seen, model, set_model):
                    print(f"{why}; no more calls made", file=sys.stderr)
                    return 1
                if not only and results[-1].usage:
                    rest = [paid.get(a.account_id) or AccountRun(account_id=a.account_id, model_error="not reached: the run was stopped") for a in accounts[len(results):]]
                    write_run(path, run_record(run_id, started, sorted(models_seen)[0] if models_seen else set_model or model, results + rest))
        if not written and no_call_finished(results):  # nothing to keep, so the next run can start without deleting a file
            first_error = next(r.model_error for r in results if r.model_error)
            print(f"no call finished, no file written: {first_error}", file=sys.stderr)
            return 1
        reported = sorted(models_seen)
        if len(reported) > 1:
            print(f"warning: the service answered with more than one model: {reported}", file=sys.stderr)
        run = run_record(run_id, started, reported[0] if reported else set_model or model, results)
        write_run(path, run)
        written.append(run)
        states = Counter("signals" if r.signals else "none" if r.none_reason else "no_data" if r.no_data else "model_error" for r in results)
        shown = sum(len(r.signals) for r in results)
        print(f"{run_id}: {dict(states)}; signals kept {shown}, dropped {sum(r.dropped for r in results)} {dict(dropped_why)}; spent ${spend.dollars:.3f}; {path}")
        if capped or stopped:
            print(f"{stopped or f'spend cap ${cap:.2f} reached'}; runs after {run_id} not made", file=sys.stderr)
            break
    if not only:
        try:
            print(flip_line(write_set(model, written)), f"-> {signals_path(model)}")
        except ValueError as exc:  # the run files are already written; only the union is missing
            print(f"{signals_path(model).name} not changed, the run files are kept: {exc}", file=sys.stderr)
            return 1
    return 0 if all(run.complete for run in written) else 1
