"""Score the runs against the labeller's labels, offline, from files. No model is called and nothing leaves the machine.

  expansion-signals eval    writes data/eval-report.json, data/eval-report.md and evals/expansion_signals/card.md

Run it with the network blocked:

  http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 ANTHROPIC_BASE_URL=http://127.0.0.1:9 \
  ANTHROPIC_API_KEY= OPENAI_API_KEY= DEEPSEEK_API_KEY= uv run expansion-signals eval

It stops with the reason, writing nothing, when an HTTP module is loaded, a run used other labels than the
committed file, a run started before the last label, the labels do not cover the pool, or a verdict does not
fit its shape. Three inputs come from other stages and may be absent: with no verdicts.json, pool-counts.json
or judge.json the rows they feed read "pending". data/problem-groups.md, also optional, holds one problem per
line, `- <reject reason type> <item id>: note`; a problem on one item in one group counts once with any reject.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, get_args

from pydantic import AwareDatetime, Field, TypeAdapter, ValidationError

from expansion_signals.ensemble import DEFAULT_MODEL, RUNS_IN_A_SET, is_flip, read_run, set_is_labelled, signals_path, union
from expansion_signals.guard import verify_quote
from expansion_signals.labels import labels_path, problems, read_items, read_labels, read_rule_labels, rule_labels_path
from expansion_signals.paths import config_dir, data_dir
from expansion_signals.schemas import (
    SIGNAL_TIER, TAXONOMY, Account, CrossReference, EvalCounts, EvalReport, ExtractionRun, JudgeRow, Label, Lead, Pending, Record,
    RejectReasonType, Sha256, Signal, SignalSet, SignalType, TypeCounts, Verdict,
)  # fmt: skip

HTTP_MODULES = ("urllib.request", "http.client", "httpx", "anthropic", "anthropic._base_client")
DEAD_PORT = "http://127.0.0.1:9"  # the discard port, which nothing here listens on: a live proxy is not a block
BLOCK_ADDRESSES = ("http_proxy", "https_proxy", "ANTHROPIC_BASE_URL")  # each pointed at DEAD_PORT
BLOCK_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY")  # blank
REFUSED = 3  # the same status extract's refusal gate uses
REAL_BAR = (8, 10)  # the labeller's chosen bar: flagged that were real. A practitioner figure, not a measured threshold
FOUND_BAR = (7, 10)  # the labeller's chosen bar: labelled that were found. Under it, the pre-registered reversal fires
KEPT_BAR = (4, 5)  # the labeller's chosen bar: leads accepted or edited
JUDGE_FAIL_BELOW = 6  # a chosen line: a score under 6 of 10 is a judge fail
JUDGE_PASS_ACTIONS = ("accept", "edit")  # accept and edit count as pass, reject as fail
JUDGE_MIN_PER_CLASS = 30  # what the judge-validation method asks of each class before agreement means much
JUDGED_FIELDS = {  # the lead's fields the judge reads; with its paragraphs, the guide and the signal list, a change to any makes its score stale
    "lead_id", "account_id", "signal_type", "tier", "product", "quote", "source_url", "signal_date",
    "why_now", "what_to_check_internally", "first_touch",
}  # fmt: skip
CARD_TEMPLATE = config_dir() / "eval-card-template.md"
JUDGE_GUIDE = config_dir() / "judge-guide.md"
RULES = config_dir() / "rules.md"  # the rule sheet the second read is made against
READ_BY_PENDING = "read_by: pending, the labeller reads the two worked cases and part 11 before this goes to anyone"
_NOTE = re.compile(r"- (\S+) (\S+): \S")


class Stop(Exception):
    """A reason the report must not be written."""


class ReportCounts(EvalCounts):
    """Until pool-counts.json exists the funnel's prefilter layer reads pending."""

    funnel: dict[str, int | Pending]


class Failure(Record):
    """One way the tool and the labels disagreed. The route is a rule on the label, not a reading of the item."""

    item_id: str
    signal_type: SignalType
    kind: Literal["missed", "not_real"]
    label_decision: Literal["take", "decline", "unsure"]
    route: Literal["abstained_with_evidence", "missing_evidence", "misread_evidence", "bad_case"]


class HeldOut(Record):
    """The paragraphs in data/held-out.json, scored on their own: labelled under the current rules, and no prompt was tuned on them."""

    items: int
    per_type: list[TypeCounts]
    failures: list[Failure]


class PoolParts(Record):
    """The pool cut by data/held-out.json, by flag and type with unsure counted as no. Read beside the whole; no bar or reversal rests on a part."""

    held_out_items: int
    held_out: list[TypeCounts]
    first_items: int
    first: list[TypeCounts]


class SignalBoxes(Record):
    """One signal type's flags on the scored paragraphs. Each flag sits in exactly one of the four columns."""

    signal_type: SignalType
    flags: int
    on_yes_right_type: int
    on_yes_other_type: int
    on_no: int
    on_ask: int
    missed: int = Field(description="Paragraphs called yes with this type that got no flag of this type")


class FourBoxes(Record):
    """A set's picks against the labels: the second read where there is one, the blind labels where there is none. A paragraph is picked when the set's union flags it under any type."""

    paragraphs: int
    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    ask_picked: int
    ask_left: int
    right_type: int = Field(description="True positives where a flag names the type the label gave")
    false_positive_ids: list[str]
    false_negative_ids: list[str]
    ask_ids: list[str]
    per_signal: list[SignalBoxes]


class SecondRead(Record):
    """What the four boxes rest on. The read was made after the runs, against the rule sheet, on a page that shows no model output."""

    rules_sha256: Sha256
    paragraphs: int
    decisions: dict[str, int]
    earliest: AwareDatetime
    latest: AwareDatetime
    first_to_last_minutes: float
    median_seconds: float
    unchanged: int
    moved: dict[str, int] = Field(description="First label to second read, such as `unsure to take`, with its count")


class Correction(Record):
    """A label re-read after a rule change. labels.json keeps the label as first saved; the scoring reads this one, and the report names it."""

    item_id: str
    decision: Literal["take", "decline", "unsure"]
    signal_type: SignalType | None
    reason: str
    corrected_at: AwareDatetime
    first_decision: Literal["take", "decline", "unsure"] | None = Field(default=None, description="The label as first saved, filled when the file is read")


class SetResult(Record):
    set_id: str
    model: str
    prompt_version: Sha256
    run_ids: list[str]
    complete: bool
    counts: ReportCounts
    not_real_on_unsure: int
    not_real_on_decline: int
    unsupported_in_runs: int
    failures: list[Failure]
    held_out: HeldOut | None = None
    pool_parts: PoolParts | None = Field(default=None, description="Where the pool is scored as one set, its two parts read on their own")
    first_saved_per_type: list[TypeCounts] | None = Field(default=None, description="By flag and type on the labels as first saved, where a label has been corrected since")
    four_boxes: FourBoxes | None = Field(default=None, description="On the whole pool, or on the held-out paragraphs where there is a second read of them")
    blind_boxes: FourBoxes | None = Field(default=None, description="The same paragraphs on the labels as first saved, where a label has been corrected since")
    reversal_fired: bool | Literal["not decided"]
    reversal_reason: str


class NetworkBlock(Record):
    """Names only, never a value. Blank means empty or not set."""

    variables_set: list[str]
    variables_blank: list[str]
    blocked: bool


class WatchRow(Record):
    kind: Literal["cross_reference_unknown", "rejected_with_revisit_date", "verdict_with_no_lead"]
    id: str
    detail: str


class JudgeFile(Record):
    """data/judge.json, written by judge.py. `scored` holds the hash of each lead as the judge saw it."""

    scored: dict[str, Sha256]
    rows: list[JudgeRow]


class Report(EvalReport):
    """The bundle ships the labels and no run files, so the report carries what the runs rested on."""

    counts: ReportCounts
    before_fix: ReportCounts | None = None
    current_set: str
    reversal_fired: bool | Literal["not decided"]
    reversal_reason: str
    sets: list[SetResult]
    run_history: list[str]
    label_decisions: dict[str, int]
    earliest_started_at: AwareDatetime
    latest_labelled_at: AwareDatetime
    labels_sha256: Sha256
    network_block: NetworkBlock
    cross_reference_tier_one: str | Pending = "pending"
    decided_at_source: str | Pending = "pending"
    judge_fail_below: int = JUDGE_FAIL_BELOW
    leads_without_verdict: list[str] = []
    leads_without_judge_row: list[str] = []
    watch_list: list[WatchRow] = []
    second_read: SecondRead | None = None
    corrections: list[Correction] = []


def network_block() -> NetworkBlock:
    named = [name for name in BLOCK_ADDRESSES + BLOCK_KEYS if os.environ.get(name)]
    blank = [name for name in BLOCK_ADDRESSES + BLOCK_KEYS if name not in named]
    dead = all(os.environ.get(name) == DEAD_PORT for name in BLOCK_ADDRESSES)
    return NetworkBlock(variables_set=named, variables_blank=blank, blocked=dead and not set(BLOCK_KEYS) & set(named))


def read_list(name: str, shape) -> list:
    return TypeAdapter(list[shape]).validate_json((data_dir() / name).read_bytes())


def read_leads() -> list[Lead]:
    return read_list("leads.json", Lead)


def judge_path() -> Path:
    return data_dir() / "judge.json"


def read_judge_file() -> JudgeFile:
    return JudgeFile.model_validate_json(judge_path().read_bytes()) if judge_path().exists() else JudgeFile(scored={}, rows=[])


def lead_sha256(lead: Lead, texts: dict[str, str]) -> str:
    """Everything the judge's score rests on, except the model, which the row names."""
    paragraphs = [texts.get(signal_id.split(":")[1], "") for signal_id in lead.signal_ids]
    seen = [lead.model_dump_json(include=JUDGED_FIELDS), *paragraphs, JUDGE_GUIDE.read_text(encoding="utf-8"), TAXONOMY.read_text(encoding="utf-8")]
    return hashlib.sha256("\n".join(seen).encode()).hexdigest()


def draft_sha256(lead: Lead) -> str:
    """The lead as drafted, so a verdict can say which draft it judged. Leaves out what code refreshes on a kept lead, and the judge's guide."""
    return hashlib.sha256(lead.model_dump_json(exclude={"rank", "account_score", "days_since_signal"}).encode()).hexdigest()


def read_sets() -> dict[str, list[ExtractionRun]]:
    """Every run file under data/runs, grouped by the set it says it belongs to, oldest first."""
    sets: dict[str, list[ExtractionRun]] = {}
    for run in sorted((read_run(path) for path in (data_dir() / "runs").rglob("run-*.json")), key=lambda run: run.started_at):
        sets.setdefault(run.set_id, []).append(run)
    return sets


def refuse_runs(runs: list[ExtractionRun], labels: list[Label], sha: str) -> None:
    """The first guarantee: labels came first, and these are the labels the runs were made after."""
    last_label = max(label.labelled_at for label in labels)
    for run in runs:
        if run.labels_sha256 != sha:
            raise Stop(f"{run.set_id} {run.run_id} was made after labels {run.labels_sha256[:12]}, and labels.json is {sha[:12]}")
        if run.started_at <= last_label:
            raise Stop(f"{run.set_id} {run.run_id} started at {run.started_at}, not after the last label at {last_label}")


def read_verdicts() -> dict[str, Verdict]:
    """No file means none. Stops at the first row that does not fit, and on a second row for one lead."""
    path = data_dir() / "verdicts.json"
    verdicts: dict[str, Verdict] = {}
    for number, row in enumerate(json.loads(path.read_bytes()) if path.exists() else [], 1):
        try:
            verdict = Verdict.model_validate(row)
        except ValidationError as exc:
            raise Stop(f"verdicts.json row {number}: {exc}") from exc
        if verdict.lead_id in verdicts:
            raise Stop(f"verdicts.json holds two rows for {verdict.lead_id}")
        verdicts[verdict.lead_id] = verdict
    return verdicts


def signal_parts(lead_id: str) -> list[list[str]]:
    """[account, item, type] per signal. A lead's id is made from its signals' ids (make_lead_id), so a verdict names them even once the lead is gone."""
    return [signal_id.split(":") for signal_id in lead_id.removeprefix("lead:").split("+")]


def read_notes(pool: set[str]) -> set[tuple[str, str]]:
    """(reject reason type, item id) from the labeller's notes."""
    found = set()
    path = data_dir() / "problem-groups.md"
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        if line.startswith("- "):
            note = _NOTE.match(line)
            if not note or note[1] not in get_args(RejectReasonType) or note[2] not in pool:
                raise Stop(f"problem-groups.md: want `- <reject reason type> <item id>: note`, got {line!r}")
            found.add((note[1], note[2]))
    return found


def prefilter_layers(pooled: int) -> dict[str, int | Pending]:
    """The keyword list decides what anyone ever sees, so its cut is a funnel layer. Absent until the items stage writes it."""
    path = data_dir() / "pool-counts.json"
    if not path.exists():
        return {"prefilter": "pending"}
    rows = json.loads(path.read_bytes())
    if sum(row["pooled"] for row in rows) != pooled:
        raise Stop(f"pool-counts.json does not sum to the {pooled} items in items.json: run expansion-signals items")
    return {name: sum(row[key] for row in rows) for name, key in (("paragraphs_read", "paragraphs"), ("dated_in_window", "dated"), ("keyword_matched", "keyword"))}


def type_rows(signals: list[Signal], taken: set[tuple[str, str]]) -> list[TypeCounts]:
    """Per type. A real flag and a found label are one pair (item, type), so the two differ only in what they are out of."""
    rows = []
    for signal_type in SignalType:
        flagged = {signal.item_id for signal in signals if signal.signal_type == signal_type}
        labelled = {item_id for item_id, kind in taken if kind == signal_type}
        both = len(flagged & labelled)
        rows.append(TypeCounts(signal_type=signal_type, tier=SIGNAL_TIER[signal_type], flagged=len(flagged), real=both, labelled=len(labelled), found=both))
    return rows


def failures_of(signals: list[Signal], labels: dict[str, Label], taken: set[tuple[str, str]], finished: set[str]) -> list[Failure]:
    """Missed: the model read the paragraph and did not flag it, or its merchant finished no run, so it never answered. Not real: a decline is a misreading; an unsure label is a doubtful case, not a firm no."""
    flagged = {(signal.item_id, signal.signal_type) for signal in signals}
    failures = [
        Failure(item_id=item, signal_type=kind, kind="missed", label_decision="take", route="abstained_with_evidence" if labels[item].account_id in finished else "missing_evidence")
        for item, kind in sorted(taken - flagged)
    ]
    for item, kind in sorted(flagged - taken):
        decision = labels[item].decision
        failures.append(Failure(item_id=item, signal_type=kind, kind="not_real", label_decision=decision, route="bad_case" if decision == "unsure" else "misread_evidence"))
    return failures


def below(count: int, out_of: int, bar: tuple[int, int]) -> bool:
    return count * bar[1] < out_of * bar[0]


def row_totals(rows: list[TypeCounts]) -> tuple[int, ...]:
    """Flagged, real, labelled, found. The bars are read on these and never per type."""
    return tuple(sum(getattr(row, field) for row in rows) for field in ("flagged", "real", "labelled", "found"))


def totals(counts: EvalCounts) -> tuple[int, ...]:
    return row_totals(counts.per_type)


def read_held_out() -> set[str]:
    """The ids scored on their own. No file means the whole pool is one set."""
    path = data_dir() / "held-out.json"
    return set(json.loads(path.read_bytes())) if path.exists() else set()


def read_corrections(labels: dict[str, Label]) -> tuple[dict[str, Label], list[Correction]]:
    """Labels re-read after a rule change, from their own file. labels.json stays as first saved, so the run guard still holds."""
    path = data_dir() / "label-corrections.json"
    rows = [Correction.model_validate(row) for row in json.loads(path.read_bytes())] if path.exists() else []
    if unknown := sorted({row.item_id for row in rows} - set(labels)):
        raise Stop(f"label-corrections.json names items with no label: {', '.join(unknown)}")
    if untyped := sorted(row.item_id for row in rows if row.decision == "take" and not row.signal_type):
        raise Stop(f"label-corrections.json takes these with no signal type: {', '.join(untyped)}")
    rows = [row.model_copy(update={"first_decision": labels[row.item_id].decision}) for row in rows]
    changed = {row.item_id: labels[row.item_id].model_copy(update={"decision": row.decision, "signal_type": row.signal_type}) for row in rows}
    return {**labels, **changed}, rows


def rules_record_path() -> Path:
    """The hash of the rule sheet the second read was made against, written by its first save."""
    return data_dir() / "rule-labels-rules.sha256"


def read_second(held: set[str], first: dict[str, Label]) -> tuple[dict[str, Label], SecondRead | None]:
    """the labeller's second read, and what it rests on. No file means none; a part-made read, or a sheet changed since, stops the report."""
    rows = read_rule_labels()
    if not rows:
        return {}, None
    second = {label.item_id: label for label in rows}
    if set(second) != held or len(rows) != len(second):
        raise Stop(f"the second read covers {len(set(second) & held)} of the {len(held)} held-out paragraphs: finish it with expansion-signals serve --second-read")
    if untyped := sorted(item for item, label in second.items() if label.decision == "take" and not label.signal_type):
        raise Stop(f"the second read takes these with no signal type: {', '.join(untyped)}")
    sha = hashlib.sha256(RULES.read_bytes()).hexdigest()
    if not rules_record_path().exists() or rules_record_path().read_text(encoding="utf-8").strip() != sha:
        raise Stop(f"{RULES.name} is not the sheet the second read was made against ({rules_record_path().name})")
    times = sorted(label.labelled_at for label in rows)
    gaps = [(later - earlier).total_seconds() for earlier, later in zip(times, times[1:])]
    moves = Counter(f"{first[item].decision} to {label.decision}" for item, label in second.items() if (first[item].decision, first[item].signal_type) != (label.decision, label.signal_type))
    return second, SecondRead(
        rules_sha256=sha, paragraphs=len(second), decisions=dict(Counter(label.decision for label in rows)), earliest=times[0], latest=times[-1],
        first_to_last_minutes=round((times[-1] - times[0]).total_seconds() / 60, 1), median_seconds=round(statistics.median(gaps), 1) if gaps else 0.0,
        unchanged=len(second) - sum(moves.values()), moved=dict(sorted(moves.items())),
    )  # fmt: skip


def taken_pairs(labels: dict[str, Label]) -> set[tuple[str, SignalType]]:
    return {(item, label.signal_type) for item, label in labels.items() if label.decision == "take" and label.signal_type}


def four_boxes(signals: list[Signal], second: dict[str, Label]) -> FourBoxes:
    """Take is yes, decline is no, and unsure is `ask an account manager`, which sits in no box."""
    flags: dict[str, set[SignalType]] = {}
    for signal in signals:
        if signal.item_id in second:
            flags.setdefault(signal.item_id, set()).add(signal.signal_type)
    yes, no, ask = ({item for item, label in second.items() if label.decision == decision} for decision in ("take", "decline", "unsure"))
    picked = set(flags)
    rows = []
    for kind in SignalType:
        on = {item for item, kinds in flags.items() if kind in kinds}
        rows.append(SignalBoxes(
            signal_type=kind, flags=len(on), on_yes_right_type=sum(1 for item in on & yes if second[item].signal_type == kind),
            on_yes_other_type=sum(1 for item in on & yes if second[item].signal_type != kind), on_no=len(on & no), on_ask=len(on & ask),
            missed=sum(1 for item in yes if second[item].signal_type == kind and item not in on),
        ))  # fmt: skip
    return FourBoxes(
        paragraphs=len(second), true_positive=len(yes & picked), false_positive=len(no & picked), false_negative=len(yes - picked), true_negative=len(no - picked),
        ask_picked=len(ask & picked), ask_left=len(ask - picked), right_type=sum(1 for item in yes & picked if second[item].signal_type in flags[item]),
        false_positive_ids=sorted(no & picked), false_negative_ids=sorted(yes - picked), ask_ids=sorted(ask), per_signal=rows,
    )  # fmt: skip


def score_set(
    runs: list[ExtractionRun], labels: dict[str, Label], texts: dict[str, str], shortlisted: int, held: set[str] | None = None, second: dict[str, Label] | None = None, blind: dict[str, Label] | None = None, alone: set[str] | None = None
) -> SetResult:
    """Everything the labels alone can say about one set. Flagged and found are counted on the set's union."""
    merged = union(runs)
    taken = taken_pairs(labels)
    flips = [signal for signal in merged.signals if is_flip(signal)]
    read = {account.account_id for run in runs for account in run.accounts if not account.no_data}
    stored = [signal for run in runs for account in run.accounts for signal in account.signals]
    finished = {account.account_id for run in runs for account in run.accounts if not account.no_data and account.model_error is None}
    failures = failures_of(merged.signals, labels, taken, finished)
    counts = ReportCounts(
        merchants_shortlisted=shortlisted, merchants_read=len(read), items=len(texts), per_type=type_rows(merged.signals, taken),
        dropped=sum(account.dropped for run in runs for account in run.accounts), unsupported_shown=0,
        flips_tier_one=sum(1 for signal in flips if signal.tier == 1), flips_tier_two=sum(1 for signal in flips if signal.tier == 2),
        unsure_labels=sum(1 for label in labels.values() if label.decision == "unsure"),
        funnel={"merchants_read": len(read), "items_pooled": len(texts), "signals_flagged": len(merged.signals)},
    )  # fmt: skip
    part = lambda ids: type_rows([signal for signal in merged.signals if signal.item_id in ids], {pair for pair in taken if pair[0] in ids})  # noqa: E731
    held_out, scored, where = None, counts, ""
    if held:
        rows = part(held)
        held_out = HeldOut(items=len(held), per_type=rows, failures=[failure for failure in failures if failure.item_id in held])
        scored, where = counts.model_copy(update={"per_type": rows}), " on the held-out paragraphs"
    fired: bool | Literal["not decided"] = "not decided"
    reason = f"the set has {len(runs)} runs, complete: {merged.complete}; a partial set cannot decide the reversal"
    if merged.complete and len(runs) == RUNS_IN_A_SET:
        _, _, labelled, found = totals(scored)
        fired = below(found, labelled, FOUND_BAR) or counts.flips_tier_one > 0
        reason = f"found {found} of {labelled}{where} against a bar of {FOUND_BAR[0]} of every {FOUND_BAR[1]}; tier-one flips {counts.flips_tier_one}"
    return SetResult(
        set_id=merged.set_id, model=runs[0].model, prompt_version=runs[0].prompt_version, run_ids=merged.run_ids, complete=merged.complete, counts=counts,
        not_real_on_unsure=sum(1 for f in failures if f.kind == "not_real" and f.label_decision == "unsure"),
        not_real_on_decline=sum(1 for f in failures if f.kind == "not_real" and f.label_decision == "decline"),
        unsupported_in_runs=sum(1 for signal in stored if not verify_quote(signal.quote, texts.get(signal.item_id, ""))),
        failures=failures, held_out=held_out,
        pool_parts=PoolParts(held_out_items=len(alone), held_out=part(alone), first_items=len(set(labels) - alone), first=part(set(labels) - alone)) if alone and not held else None,
        first_saved_per_type=type_rows(merged.signals, taken_pairs(blind)) if blind and not second else None,
        four_boxes=four_boxes(merged.signals, second or labels), blind_boxes=four_boxes(merged.signals, blind) if blind and not second else None,
        reversal_fired=fired, reversal_reason=reason,
    )  # fmt: skip


def apply_verdicts(counts: ReportCounts, verdicts: dict[str, Verdict], notes: set[tuple[str, str]]) -> str:
    """Fill the counts only verdicts can give; returns the tier-one cross-reference count, which is read first and never blended into a weighted figure.

    A verdict exists only on a lead, and only a pass becomes a lead, so this checks passes: nobody records agreement with a fail or unknown row.
    """
    actions = Counter(verdict.action for verdict in verdicts.values())
    noted = {item for reason, item in notes if reason == "cross_reference_wrong"}
    right = {lead_id for lead_id, v in verdicts.items() if v.reject_reason_type != "cross_reference_wrong" and not noted & {part[1] for part in signal_parts(lead_id)}}
    tier_one = {lead_id for lead_id in verdicts if SIGNAL_TIER[SignalType(signal_parts(lead_id)[0][2])] == 1}
    counts.cross_reference_right, counts.cross_reference_checked = len(right), len(verdicts)
    counts.leads_accepted, counts.leads_rejected, counts.leads_edited = actions["accept"], actions["reject"], actions["edit"]
    changed = sum(1 for verdict in verdicts.values() if verdict.edit and verdict.action != "reject")  # an accepted lead can have its email changed too
    counts.first_touch_unchanged, counts.first_touch_edited, counts.first_touch_discarded = actions["accept"] + actions["edit"] - changed, changed, actions["reject"]
    counts.median_seconds_to_verdict = statistics.median(verdict.seconds_to_verdict for verdict in verdicts.values())
    counts.funnel["accepted_or_edited"] = actions["accept"] + actions["edit"]
    return f"{len(tier_one & right)} of {len(tier_one)}"


def judge_results(leads: list[Lead], verdicts: dict[str, Verdict], texts: dict[str, str]) -> tuple[list[JudgeRow], str | Pending, list[str]]:
    """Judge rows with the labeller's verdict beside them. A row scored on an older draft does not count; a lead rejected and since dropped from leads.json keeps its row."""
    saved = read_judge_file()
    by_lead = {row.lead_id: row for row in saved.rows}
    current = {lead.lead_id for lead in leads if lead.lead_id in by_lead and saved.scored.get(lead.lead_id) == lead_sha256(lead, texts)}
    gone = [row.lead_id for row in saved.rows if row.lead_id in verdicts and row.lead_id not in {lead.lead_id for lead in leads}]
    rows = []
    for lead_id in [lead.lead_id for lead in leads if lead.lead_id in current] + gone:
        row, verdict = by_lead[lead_id], verdicts.get(lead_id)
        rows.append(row.model_copy(update={"verdict": verdict.action, "agrees": (row.score >= JUDGE_FAIL_BELOW) == (verdict.action in JUDGE_PASS_ACTIONS)}) if verdict else row)
    missing = [lead.lead_id for lead in leads if lead.lead_id not in current]
    compared = [row for row in rows if row.agrees != "pending"]
    if not compared:
        return rows, "pending", missing
    rejected = [row for row in compared if row.verdict == "reject"]
    kept = [row for row in compared if row.verdict != "reject"]
    return rows, (
        f"{sum(row.agrees for row in compared)} of {len(compared)} agree. Of {len(rejected)} leads rejected the judge failed {sum(row.agrees for row in rejected)}; "
        f"of {len(kept)} accepted or edited it passed {sum(row.agrees for row in kept)}. "
        f"Not validated, directional: the method asks for {JUDGE_MIN_PER_CLASS} in each class, so this is a reading on these leads and is never used as truth."
    ), missing  # fmt: skip


def build_report() -> Report:
    items, labels = read_items(), read_labels()
    if found := problems(items, labels):
        raise Stop("the labels cannot be scored against: " + "; ".join(found))
    sets = read_sets()
    runs = [run for group in sets.values() for run in group]
    if not runs:
        raise Stop(f"no run files under {data_dir() / 'runs'}")
    labels_sha = hashlib.sha256(labels_path().read_bytes()).hexdigest()
    refuse_runs(runs, labels, labels_sha)
    by_item, texts = {label.item_id: label for label in labels}, {item.item_id: item.text for item in items}
    shortlisted = len(read_list("accounts.json", Account))
    blind, (by_item, corrections) = by_item, read_corrections(by_item)
    held = read_held_out()
    second, second_read = read_second(held, by_item)
    split = held if second else set()  # the labeller's call of 5 Nov: with no second read, the pool is scored as one set
    results = {set_id: score_set(group, by_item, texts, shortlisted, split, second, blind if corrections else None, held) for set_id, group in sets.items()}

    saved = SignalSet.model_validate_json(signals_path(DEFAULT_MODEL).read_bytes())
    if saved.set_id not in results:
        raise Stop(f"signals.json names set {saved.set_id}, and no run file belongs to it")
    current = results[saved.set_id]
    presence = lambda signals: {(s.signal_id, frozenset(s.runs_present), frozenset(s.runs_finished)) for s in signals}  # noqa: E731
    if presence(union(sets[current.set_id]).signals) != presence(saved.signals):
        raise Stop("signals.json is not the union of its runs: run expansion-signals ensemble")
    crossrefs = read_list("crossrefs.json", CrossReference)
    if {row.signal_id for row in crossrefs} != {signal.signal_id for signal in saved.signals}:
        raise Stop("signals.json and crossrefs.json disagree: run expansion-signals xref --signals")

    leads, verdicts = read_leads(), read_verdicts()
    passes = {row.signal_id for row in crossrefs if row.result == "pass"}
    if stale := [lead.lead_id for lead in leads if not set(lead.signal_ids) <= passes]:
        raise Stop(f"leads.json holds leads with no passing cross-reference ({', '.join(stale)}): run expansion-signals draft")
    notes = read_notes(set(texts))
    found = notes | {(v.reject_reason_type, part[1]) for v in verdicts.values() if v.action == "reject" for part in signal_parts(v.lead_id)}
    watch = [WatchRow(kind="cross_reference_unknown", id=row.signal_id, detail=row.reason) for row in crossrefs if row.result == "unknown"]
    watch += [
        WatchRow(kind="rejected_with_revisit_date", id=v.lead_id, detail=f"revisit {v.revisit_date}: {v.reason}")
        for v in verdicts.values() if v.action == "reject" and v.revisit_date
    ]  # fmt: skip
    in_file = {lead.lead_id for lead in leads}
    watch += [
        WatchRow(kind="verdict_with_no_lead", id=lead_id, detail=f"{v.action}, and leads.json no longer holds this lead; the verdict counts here still include it")
        for lead_id, v in verdicts.items() if lead_id not in in_file
    ]  # fmt: skip
    counts = current.counts
    counts.unsupported_shown = sum(1 for lead in leads if not any(verify_quote(lead.quote, texts.get(signal_id.split(":")[1], "")) for signal_id in lead.signal_ids))
    counts.funnel = {
        "merchants_read": counts.merchants_read, **prefilter_layers(counts.items), "items_pooled": counts.items, "signals_flagged": len(saved.signals),
        "cross_reference_pass": len(passes), "leads": len(leads), "on_the_watch_list": len({row.id for row in watch}),
    }  # fmt: skip
    tier_one = apply_verdicts(counts, verdicts, notes) if verdicts else "pending"
    if verdicts or found:
        groups = Counter(reason for reason, _ in found)
        counts.problem_groups = {reason: groups[reason] for reason in get_args(RejectReasonType)}
    rows, agreement, no_row = judge_results(leads, verdicts, texts)
    older = list(results.values())[:list(results).index(current.set_id)]  # read_sets gives them oldest first; a stopped re-run is newer, and unfinished
    earlier = [result for result in older if result.model == current.model and result.complete]
    return Report(
        generated_at=datetime.now(timezone.utc), counts=counts, before_fix=earlier[0].counts if earlier else None, judge=rows, judge_agreement=agreement,
        current_set=current.set_id, reversal_fired=current.reversal_fired, reversal_reason=current.reversal_reason, sets=list(results.values()),
        run_history=[
            f"{run.started_at:%Y-%m-%d} · {run.run_id} · {run.model} · labels {run.labels_sha256[:12]} · signals kept {sum(len(a.signals) for a in run.accounts)}, dropped {sum(a.dropped for a in run.accounts)}"
            for run in runs
        ],
        label_decisions=dict(Counter(label.decision for label in by_item.values())),
        earliest_started_at=min(run.started_at for run in runs), latest_labelled_at=max(label.labelled_at for label in labels), labels_sha256=labels_sha,
        network_block=network_block(), cross_reference_tier_one=tier_one, decided_at_source="the browser that saved the verdict" if verdicts else "pending",
        leads_without_verdict=[lead.lead_id for lead in leads if lead.lead_id not in verdicts] if verdicts else [], leads_without_judge_row=no_row, watch_list=watch, second_read=second_read, corrections=corrections,
    )  # fmt: skip


def of(count: int, out_of: int) -> str:
    return f"{count} of {out_of}"


def reading(fails: bool) -> str:
    return "below the bar" if fails else "meets the bar"


def bar_text(bar: tuple[int, int], what: str) -> str:
    return f"at least {bar[0]} of every {bar[1]} {what}"


def fired_text(fired: bool | str) -> str:
    return "Not decided" if fired == "not decided" else "Fired" if fired else "Did not fire"


def type_table(counts: EvalCounts) -> list[str]:
    lines = ["| Signal type | Tier | Flagged | Real, of those flagged | Found, of those labelled |", "|---|---|---|---|---|"]
    for row in counts.per_type:
        real = of(row.real, row.flagged) if row.flagged else "none flagged"
        found = of(row.found, row.labelled) if row.labelled else "no labelled instance"
        lines.append(f"| {row.signal_type.value} | {row.tier} | {row.flagged} | {real} | {found} |")
    flagged, real, labelled, found = totals(counts)
    return lines + [f"| Total | | {flagged} | {of(real, flagged)} | {of(found, labelled)} |"]


def box_table(boxes: FourBoxes, second: bool = True) -> list[str]:
    yes, no = boxes.true_positive + boxes.false_negative, boxes.false_positive + boxes.true_negative
    return [
        f"| {'The rule sheet says' if second else 'the labeller labelled it'} | Tool picked | Tool left alone | Total |",
        "|---|---|---|---|",
        f"| Yes, a signal | {boxes.true_positive} true positive | {boxes.false_negative} false negative | {yes} |",
        f"| No | {boxes.false_positive} false positive | {boxes.true_negative} true negative | {no} |",
        f"| {'Ask an account manager' if second else 'Unsure, in no box'} | {boxes.ask_picked} | {boxes.ask_left} | {boxes.ask_picked + boxes.ask_left} |",
        f"| Total | {boxes.true_positive + boxes.false_positive + boxes.ask_picked} | {boxes.false_negative + boxes.true_negative + boxes.ask_left} | {boxes.paragraphs} |",
    ]


def signal_table(boxes: FourBoxes, second: bool = True) -> list[str]:
    """Per signal type, by flag. A flag on a yes paragraph under another type is counted here and nowhere else."""
    lines = [f"| Signal type | Flags | On a yes, right type | On a yes, other type | On a no | On an {'ask' if second else 'unsure'} | Missed |", "|---|---|---|---|---|---|---|"]
    for row in boxes.per_signal:
        lines.append(f"| {row.signal_type.value} | {row.flags} | {row.on_yes_right_type} | {row.on_yes_other_type} | {row.on_no} | {row.on_ask} | {row.missed} |")
    total = lambda field: sum(getattr(row, field) for row in boxes.per_signal)  # noqa: E731
    return lines + [f"| Total | {total('flags')} | {total('on_yes_right_type')} | {total('on_yes_other_type')} | {total('on_no')} | {total('on_ask')} | {total('missed')} |"]


def box_lines(boxes: FourBoxes, second: bool = True) -> list[str]:
    called = boxes.true_positive + boxes.false_positive + boxes.false_negative + boxes.true_negative
    words = ("the rules call a signal", "the rules could call", "the rules send to an account manager", "the second read", "Ask an account manager")
    signal, could, ask, source, ask_name = words if second else ("labelled a signal", "labelled yes or no", "labelled unsure", "the labels", "Unsure")
    return [
        f"- Caught: {of(boxes.true_positive, boxes.true_positive + boxes.false_negative)} of the paragraphs {signal}.",
        f"- Picks that were right: {of(boxes.true_positive, boxes.true_positive + boxes.false_positive)} of the picks on paragraphs {could}. {boxes.ask_picked} more picks are on paragraphs {ask}.",
        f"- Right signal type: {of(boxes.right_type, boxes.true_positive)} of the true positives.",
        f"- The tool and {source} agree on {of(boxes.true_positive + boxes.true_negative, called)} of the paragraphs {could}. Picking nothing would agree on {of(boxes.false_positive + boxes.true_negative, called)}.",
        f"- False positives: {', '.join(boxes.false_positive_ids) or 'none'}. False negatives: {', '.join(boxes.false_negative_ids) or 'none'}. {ask_name}: {', '.join(boxes.ask_ids) or 'none'}.",
    ]


def correction_lines(corrections: list[Correction], blind: FourBoxes | None) -> list[str]:
    """Each label changed after the runs, and what the boxes read without the change."""
    if not corrections or not blind:
        return []
    kind = lambda row: f" as {row.signal_type.value}" if row.signal_type else ""  # noqa: E731
    return [
        f"Labels corrected after the runs: {len(corrections)}. labels.json keeps each as first saved.", "",
        *[f"- {row.item_id}: {row.first_decision} to {row.decision}{kind(row)}, {row.corrected_at:%Y-%m-%d}. {row.reason}" for row in corrections], "",
        f"On the labels as first saved the boxes read {blind.true_positive} true positive, {blind.false_positive} false positive, {blind.false_negative} false negative and {blind.true_negative} true negative: "
        f"picks that were right {of(blind.true_positive, blind.true_positive + blind.false_positive)}, caught {of(blind.true_positive, blind.true_positive + blind.false_negative)}.", "",
    ]  # fmt: skip


def bar_rows(counts: EvalCounts) -> list[str]:
    """By flag and type with unsure counted as no, the rule set before any run. The page shows these rows too."""
    flagged, real, labelled, found = totals(counts)
    kept_cell, kept_reading = "pending", "pending"
    if counts.leads_accepted != "pending":
        kept, decided = counts.leads_accepted + counts.leads_edited, counts.leads_accepted + counts.leads_edited + counts.leads_rejected
        kept_cell, kept_reading = of(kept, decided), reading(below(kept, decided, KEPT_BAR))
    return [
        "| Count | Result | the labeller's chosen bar | Reading |",
        "|---|---|---|---|",
        f"| Real, of those flagged | {of(real, flagged)} | {bar_text(REAL_BAR, 'flagged')} | {reading(below(real, flagged, REAL_BAR))} |",
        f"| Found, of those labelled | {of(found, labelled)} | {bar_text(FOUND_BAR, 'labelled')} | {reading(below(found, labelled, FOUND_BAR))} |",
        f"| Unsupported quotes shown | {counts.unsupported_shown} | 0 | {reading(counts.unsupported_shown > 0)} |",
        f"| Tier-one flips | {counts.flips_tier_one} | 0 | {reading(counts.flips_tier_one > 0)} |",
        f"| Leads accepted or edited | {kept_cell} | {bar_text(KEPT_BAR, 'leads')} | {kept_reading} |",
    ]


def later_reading_rows(boxes: FourBoxes, second: bool) -> list[str]:
    """The two count rows on the four boxes, which leave unsure out. This reading came after the results, so its rows never say a bar was met."""
    right, picks, to_find = boxes.true_positive, boxes.true_positive + boxes.false_positive, boxes.true_positive + boxes.false_negative
    real_name, found_name = ("Picks that were right, of those the rules could call", "Caught, of those the rules call a signal") if second else ("Picks that were right, of picks on a yes or a no", "Caught, of those labelled a signal")
    word = lambda fails: "below that number" if fails else "at or above that number on this reading only"  # noqa: E731
    return [
        "| Count | Result on this reading | the labeller's chosen bar | Reading |",
        "|---|---|---|---|",
        f"| {real_name} | {of(right, picks)} | {bar_text(REAL_BAR, 'flagged')} | {word(below(right, picks, REAL_BAR))} |",
        f"| {found_name} | {of(right, to_find)} | {bar_text(FOUND_BAR, 'labelled')} | {word(below(right, to_find, FOUND_BAR))} |",
    ]


def second_read_lines(second: SecondRead) -> list[str]:
    moved = ", ".join(f"{name} {count}" for name, count in second.moved.items()) or "none"
    return [
        f"the labeller re-read the {second.paragraphs} held-out paragraphs against `config/rules.md` (hash `{second.rules_sha256[:12]}`) between {second.earliest:%Y-%m-%d %H:%M} and {second.latest:%H:%M} UTC, on the label page, which shows no model output. Take is yes, decline is no, and unsure is ask an account manager.",
        f"The read took {second.first_to_last_minutes} minutes first to last, a median of {second.median_seconds} seconds a paragraph. {second.unchanged} calls match the first label. Moved: {moved}.",
        "It was made after the runs, and the labeller had seen summary results of them, so it is not blind in the way the first labels were. The sheet was drafted by an agent that saw the first 31 paragraphs and no model output, and the labeller approved it before the read.",
    ]


def bar_counts(report: Report) -> ReportCounts:
    """What the bars are read on: the held-out paragraphs where there are any, the whole pool where there are none."""
    current = next(result for result in report.sets if result.set_id == report.current_set)
    return report.counts.model_copy(update={"per_type": current.held_out.per_type}) if current.held_out else report.counts


def bars_section(report: Report) -> list[str]:
    """The result first, on the rule set before any run, then the later reading under its own label. The report and the card both print this."""
    current = next(result for result in report.sets if result.set_id == report.current_set)
    boxes, blind, second = current.four_boxes, current.blind_boxes, report.second_read
    where = ", on the held-out paragraphs" if current.held_out else ""
    lines = [
        f"The result is read by flag and type with unsure counted as no{where}: a flag is real only on a paragraph labelled take under that same type. That is the rule set before any run. The bars are practitioner figures the labeller chose before the first run, not measured thresholds.",
        "", *bar_rows(bar_counts(report)), "",
    ]  # fmt: skip
    if current.first_saved_per_type:
        flagged, real, labelled, found = row_totals(current.first_saved_per_type)
        lines += [f"Without the label correction listed under the four boxes, the same two rows read {of(real, flagged)} and {of(found, labelled)}.", ""]
    if parts := current.pool_parts:
        h_flagged, h_real, h_labelled, h_found = row_totals(parts.held_out)
        f_flagged, f_real, f_labelled, f_found = row_totals(parts.first)
        applied = "With the correction applied, the" if report.corrections else "The"
        lines += [f"{applied} same two rows read {of(h_real, h_flagged)} and {of(h_found, h_labelled)} on the {parts.held_out_items} paragraphs in `data/held-out.json` alone, and {of(f_real, f_flagged)} and {of(f_found, f_labelled)} on the first {parts.first_items}.", ""]
    if second:
        lines += ["### The second read, made after the results", "", "This read was made after the runs and it is not the result. It reads the same two bars on the four boxes below, on the held-out paragraphs. A pick on a paragraph the rules send to an account manager counts for neither row."]
    else:
        lines += ["### The four-box reading, chosen after the results", "", "the labeller chose this reading after seeing the results and it is not the result. It reads the same two bars on the four boxes below, where a paragraph counts once under any type and a pick on a paragraph labelled unsure counts for neither row."]
    lines += ["", *later_reading_rows(boxes, bool(second))]
    if blind:
        lines += ["", f"Without the label correction, the same two rows read {of(blind.true_positive, blind.true_positive + blind.false_positive)} and {of(blind.true_positive, blind.true_positive + blind.false_negative)}."]
    return lines


def failure_lines(failures: list[Failure]) -> list[str]:
    return [f"- {f.kind.replace('_', ' ')}: {f.item_id} as {f.signal_type.value}; labelled {f.label_decision}; route {f.route}" for f in failures] or ["None."]


def other_set_lines(report: Report) -> list[str]:
    lines = []
    for result in report.sets:
        if result.set_id != report.current_set:
            flagged, real, labelled, found = totals(result.counts)
            held = ""
            if result.held_out:
                h_flagged, h_real, h_labelled, h_found = totals(result.counts.model_copy(update={"per_type": result.held_out.per_type}))
                held = f"held-out flagged {h_flagged}, real {of(h_real, h_flagged)}, found {of(h_found, h_labelled)}; whole pool "
            if boxes := result.four_boxes:
                lead, rest = ("second read", "first pass") if report.second_read else (f"four boxes on {boxes.paragraphs} paragraphs", "by flag and type, unsure as no:")
                held = f"{lead} {boxes.true_positive} true positive, {boxes.false_positive} false positive, {boxes.false_negative} false negative, {boxes.true_negative} true negative; {rest} {held}"
            lines.append(f"- {result.set_id}: {held}flagged {flagged}, real {of(real, flagged)}, found {of(found, labelled)}, flips tier one {result.counts.flips_tier_one} and tier two {result.counts.flips_tier_two}, dropped {result.counts.dropped}, complete {result.complete}")
    return lines or ["None."]


def judge_lines(report: Report) -> list[str]:
    lines = [f"A score under {JUDGE_FAIL_BELOW} of 10 is a judge fail, a chosen line. Accept and edit count as pass, reject as fail.", ""]
    if report.judge:
        lines += ["| Lead | Judge model | Score | Verdict | Agrees | Judge's reason |", "|---|---|---|---|---|---|"]
        lines += [f"| {row.lead_id} | {row.model} | {row.score} | {row.verdict} | {row.agrees} | {' '.join(row.reason.split()).replace('|', '/')} |" for row in report.judge]
        lines.append("")
    if report.leads_without_judge_row:
        lines += [f"No current judge row: {', '.join(report.leads_without_judge_row)}.", ""]
    return lines + [f"Agreement: {report.judge_agreement}"]


def write_markdown(report: Report) -> None:
    counts = report.counts
    current = next(result for result in report.sets if result.set_id == report.current_set)
    block = report.network_block
    checked = "pending" if counts.cross_reference_checked == "pending" else of(counts.cross_reference_right, counts.cross_reference_checked)
    boxes, blind, second = current.four_boxes, current.blind_boxes, report.second_read
    head = lambda text: f"## {'First pass, blind labels' if second else 'By flag and type, unsure counted as no'}: {text[0].lower()}{text[1:]}"  # noqa: E731
    picked = "A paragraph is picked when any of the set's runs flags it under any type."
    part = lambda b: [*box_table(b, bool(second)), "", *box_lines(b, bool(second)), "", "By signal type, counting flags:", "", *signal_table(b, bool(second)), ""]  # noqa: E731
    if second:
        box_section = ["## The four boxes, held-out paragraphs", "", "This is the later reading under Against the bars, not the result.", "", *second_read_lines(second), "", picked, "", *part(boxes)]
    else:
        basis = "This is the later reading under Against the bars, not the result. Scored against the labeller's labels, saved before any run. Take is yes and decline is no. Unsure sits in no box and has its own row."
        box_section = [f"## The four boxes, all {boxes.paragraphs} paragraphs", "", f"{basis} {picked}", "", *part(boxes), *correction_lines(report.corrections, blind)]
    lines = [
        f"# Eval report: the back-book tool on {counts.merchants_read} merchants", "",
        f"Status: {report.status}. Written {report.generated_at:%Y-%m-%d %H:%M} UTC by `expansion-signals eval`, from files, with no model call.", "",
        f"These counts show how the tool fails on {counts.merchants_read} merchants picked for having a readable newsroom, against one person's labels. They do not state a rate. Counts are of the pooled items, not of the whole page. " + "The result is read by flag and type with unsure counted as no, the rule set before any run. " + ("The four boxes are a later reading against a second read under written rules, made after the runs." if second else "The four boxes are a later reading, chosen after the results, against the blind labels; they leave unsure out."), "",
        "## Funnel", "", f"{of(counts.merchants_read, counts.merchants_shortlisted)} merchants read.", "",
        *[f"- {name.replace('_', ' ')}: {value}" for name, value in counts.funnel.items()], "",
        "## Against the bars", "", *bars_section(report), "",
        *box_section,
        *([head("Per signal type, held-out paragraphs"), "", *type_table(bar_counts(report)), "", "Where they disagree:", "", *failure_lines(current.held_out.failures), ""] if current.held_out else []),
        head("Per signal type, whole pool"), "", *type_table(counts), "",
        head("Where the tool and the labels disagree"), "", *failure_lines(current.failures), "",
        f"Not-real flags on the {counts.unsure_labels} unsure items: {current.not_real_on_unsure}. On declined items: {current.not_real_on_decline}.", "",
        "## Stability and the quote guard", "",
        f"- Flips over {len(current.run_ids)} runs: tier one {counts.flips_tier_one}, tier two {counts.flips_tier_two}. Set complete: {current.complete}.",
        f"- Dropped by the guard over those runs: {counts.dropped}.",
        f"- Stored quotes not found in their item, recounted from items.json: {current.unsupported_in_runs}.", "",
        "## The model reversal", "", f"{fired_text(report.reversal_fired)}: {report.reversal_reason}.", "", "Other sets:", "", *other_set_lines(report), "",
        "## Cross-reference", "", f"Right, of those with a verdict: {checked}. Tier one: {report.cross_reference_tier_one}. A verdict exists only on a lead, so this covers passes; fail and unknown rows have no verdict.", "",
        "## Leads and first touches", "",
        f"- Accepted {counts.leads_accepted}, rejected {counts.leads_rejected}, edited {counts.leads_edited}.",
        f"- First touch unchanged {counts.first_touch_unchanged}, edited {counts.first_touch_edited}, discarded {counts.first_touch_discarded}.",
        f"- Median seconds to a verdict: {counts.median_seconds_to_verdict}. Time source: {report.decided_at_source}.",
        *([f"- No verdict yet: {', '.join(report.leads_without_verdict)}."] if report.leads_without_verdict else []), "",
        "## Problem groups", "", *([f"- {reason}: {count}" for reason, count in counts.problem_groups.items()] or ["pending"]), "",
        "## Watch list", "", *([f"- {row.kind}: {row.id}. {row.detail}" for row in report.watch_list] or ["Empty."]), "",
        "## The second vendor's judge", "", *judge_lines(report), "",
        "## What this run rests on", "",
        f"- Labels hash: `{report.labels_sha256}`. Latest label {report.latest_labelled_at:%Y-%m-%d %H:%M:%S} UTC; earliest run {report.earliest_started_at:%Y-%m-%d %H:%M:%S} UTC.",
        f"- Network block: {'on' if block.blocked else 'not on'}. Variables set: {', '.join(block.variables_set) or 'none'}. Blank: {', '.join(block.variables_blank) or 'none'}.",
    ]  # fmt: skip
    (data_dir() / "eval-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_card(report: Report) -> None:
    """The card's fixed words are config/eval-card-template.md; its numbers come from the report. A sign-off stands only while nothing else on the card has changed."""
    counts = report.counts
    current = next(result for result in report.sets if result.set_id == report.current_set)
    path = data_dir().parent / "evals" / "expansion_signals" / "card.md"
    missed = [failure.item_id for failure in current.failures if failure.kind == "missed"]
    not_real = [failure.item_id for failure in current.failures if failure.kind == "not_real"]
    flagged, real, labelled, found = totals(bar_counts(report))
    boxes, blind, second = current.four_boxes, current.blind_boxes, report.second_read
    first_pass = f"{'held-out ' if current.held_out else ''}flagged {flagged}, real {of(real, flagged)}, found {of(found, labelled)}"
    if second:
        frame = f"counts over the pooled items of {counts.merchants_read} merchants. The four boxes read the {boxes.paragraphs} held-out paragraphs against one person's second read under the written rule sheet; ask an account manager sits in no box."
        box_block = "\n".join([*box_table(boxes), "", *box_lines(boxes), "", *second_read_lines(second)])
        comparison = f"{current.set_id}: first pass, by flag and type with unsure as no: {first_pass}. Later reading: {boxes.true_positive} true positive, {boxes.false_positive} false positive, {boxes.false_negative} false negative, {boxes.true_negative} true negative on the second read."
        to_find = boxes.true_positive + boxes.false_negative
        list_frame = "This list is the first pass over the whole pool, against the blind labels with unsure counted as no:"
    else:
        where = f"the {boxes.paragraphs} pooled paragraphs"
        frame = f"counts over the pooled items of {counts.merchants_read} merchants, against one person's labels, saved before any run."
        box_block = "\n".join([*box_table(boxes, False), "", *box_lines(boxes, False), "", *correction_lines(report.corrections, blind)]).rstrip()
        comparison = f"{current.set_id}: by flag and type, unsure as no: {first_pass}. Later four-box reading: {boxes.true_positive} true positive, {boxes.false_positive} false positive, {boxes.false_negative} false negative, {boxes.true_negative} true negative on {where}."
        to_find = boxes.true_positive + boxes.false_negative
        list_frame = "This list is by flag and type over the whole pool, with unsure counted as no:"
    text = CARD_TEMPLATE.read_text(encoding="utf-8").format(
        read_by=READ_BY_PENDING,
        items=counts.items, take=report.label_decisions.get("take", 0), decline=report.label_decisions.get("decline", 0), unsure=report.label_decisions.get("unsure", 0),
        worked=", ".join(dict.fromkeys((missed or not_real)[:1] + not_real[:1])),
        results="\n".join(bars_section(report)), merchants=counts.merchants_read, failures="\n".join(failure_lines(current.failures)),
        frame=frame, boxes=box_block, list_frame=list_frame, to_find=to_find,
        comparison=f"{comparison} {fired_text(report.reversal_fired)}, {'on the first pass' if second else 'by flag and type'}: {report.reversal_reason}.",
        others="\n".join(other_set_lines(report)), judge=report.judge_agreement, history="\n".join(report.run_history),
    )  # fmt: skip
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    if signed := re.search(r"^read_by: .*$", old, re.M):
        text = old if old.replace(signed[0], READ_BY_PENDING) == text else text
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    if loaded := [name for name in HTTP_MODULES if name in sys.modules]:
        print(f"eval stopped, nothing written: an HTTP module is loaded ({', '.join(loaded)}), and the report must need no network", file=sys.stderr)
        return REFUSED
    signals = data_dir() / "signals.json"
    if signals.exists() and not set_is_labelled(set_id := SignalSet.model_validate_json(signals.read_bytes()).set_id):
        print(f"eval: {set_id} was run without labels, so every count that needs one is unmeasured; nothing written. `expansion-signals exhibit` shows the leads.")
        return 0
    try:
        report = build_report()
    except (Stop, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"eval stopped, nothing written: {exc!r}" if isinstance(exc, (KeyError, TypeError)) else f"eval stopped, nothing written: {exc}", file=sys.stderr)
        return REFUSED
    lines = ",\n".join(f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}" for key, value in report.model_dump(mode="json").items())
    (data_dir() / "eval-report.json").write_text("{\n" + lines + "\n}\n", encoding="utf-8")
    write_markdown(report)
    write_card(report)
    flagged, real, labelled, found = totals(report.counts)
    boxes = next(result for result in report.sets if result.set_id == report.current_set).four_boxes
    print(
        f"{report.current_set}: {boxes.true_positive} true positive, {boxes.false_positive} false positive, {boxes.false_negative} false negative, {boxes.true_negative} true negative on {boxes.paragraphs} paragraphs; "
        f"flagged {flagged}, real {of(real, flagged)}, found {of(found, labelled)}; {fired_text(report.reversal_fired).lower()}; "
        f"judge rows {len(report.judge)}, leads with none {len(report.leads_without_judge_row)}; network block on: {report.network_block.blocked}"
    )
    return 0
