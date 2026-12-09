"""Write exhibit/data.js, which the review page loads with <script src>, so the page opens from disk with no server.

  expansion-signals exhibit          writes exhibit/data.js from the JSON files; this module is its one writer
  expansion-signals exhibit --check  writes nothing; exits 1 if the file differs from what the JSON files give, or a verdict judged an older draft

The reject reasons, the actions and the signal types come from the record shapes, so the page never spells
them. No model is called. Run it after `expansion-signals eval`: the page's counts are that report's.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import get_args

from expansion_signals.eval import (
    Report,
    Stop,
    bar_rows,
    draft_sha256,
    fired_text,
    other_set_lines,
    read_leads,
    read_list,
    read_verdicts,
    type_table,
)
from expansion_signals.ensemble import read_set, set_is_labelled
from expansion_signals.labels import read_items
from expansion_signals.paths import data_dir
from expansion_signals.probe import WINDOW_DAYS
from expansion_signals.schemas import (
    SIGNAL_TIER,
    Account,
    CrossReference,
    Lead,
    RejectReasonType,
    SalesforceRecord,
    SetAside,
    Signal,
    SignalSet,
    SignalType,
    Verdict,
    VerdictAction,
    make_lead_id,
)
from expansion_signals.serve import closed_sets
from expansion_signals.vendor import VENDOR
from expansion_signals.xref import CoverageRow, find_row, load_coverage

REFUSED = 3  # the same status eval and extract refuse with
RECORD_DUE_DAYS = 7  # chosen: one weekly review cycle to send the first touch
RECORD_SOURCE = "Back-book signal, public page"
RECORD_NEXT_STEP = "Send the first touch; confirm the four AM fields"
VALUE_BASIS = "Extra routed volume times this merchant's net take rate. Not sized here: routed volume is internal. Payment volume is never revenue."
ONE_LINE = "Leads from your existing customers' own news: {merchants} customers you name publicly, {days} days of their own press."
PRODUCT_WORDS = {product: copy.words for product, copy in VENDOR.products.items() if copy.words}  # what each product does, in plain words (config/vendor.json)
_NOTE_TEXT = re.compile(r"- \S+ (\S+): (.+)")


def data_js_path() -> Path:
    return data_dir().parent / "exhibit" / "data.js"


def closed_lists() -> dict:
    actions = {action[0].upper(): action for action in get_args(VerdictAction)}
    if len(actions) != len(get_args(VerdictAction)):
        raise ValueError(f"two actions share a first letter: {get_args(VerdictAction)}")
    sets = closed_sets()
    return {
        "actions": [{"key": key, "name": action} for key, action in actions.items()],
        "reject_reasons": list(get_args(RejectReasonType)),
        "signal_types": [{key: row[key] for key in ("name", "tier", "counts_when")} for row in sets["types"]],
        "disqualifiers": sets["disqualifiers"],
    }


def record_fields(lead: Lead, merchant: str) -> dict:
    """Everything of the record but its two dates, which the browser stamps on accept. Built through the shape, so an accept cannot fail it."""
    record = SalesforceRecord(
        account_id=lead.account_id, lead_id=lead.lead_id, opportunity_name=f"{merchant}: {lead.product}", source=RECORD_SOURCE, product=lead.product,
        evidence_url=lead.source_url, signal_quote=lead.quote, next_step=RECORD_NEXT_STEP, value_basis=VALUE_BASIS, meddpicc=lead.meddpicc,
        due_date=date.today(), created_at=datetime.now(UTC),
    )  # fmt: skip
    return record.model_dump(mode="json", exclude={"due_date", "created_at"})


def lead_row(lead: Lead, account: Account, xref: CrossReference, row: CoverageRow, signal: Signal, paragraph: str) -> dict:
    """draft.py makes one lead per signal, so signal_ids[0] is the lead's signal."""
    merchant = account.name
    return {
        **lead.model_dump(mode="json"),
        "merchant": merchant,
        "draft_sha256": draft_sha256(lead),
        "paragraph": paragraph,
        "crossref": {
            **xref.model_dump(mode="json", include={"result", "coverage_url", "coverage_fetched_at"}),
            "page_quote": row.quote,
            "offer_words": PRODUCT_WORDS.get(lead.product, ""),
            "story_url": account.customer_story,
            "in_use": account.products_in_use,
        },
        "runs": f"{len(signal.runs_present)} of {len(signal.runs_finished)}",
        "record": record_fields(lead, merchant),
    }


def table(markdown_rows: list[str]) -> list[list[str]]:
    """The report's own tables as cells, so the page shows its numbers and its bars without working out either."""
    return [[cell.strip().replace("_", " ") for cell in row.strip().strip("|").split("|")] for row in markdown_rows if set(row) - set("|-")]


def note_texts() -> dict[str, str]:
    """Item id to the labeller's line in problem-groups.md. eval.py has already refused any line off the format."""
    path = data_dir() / "problem-groups.md"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return {match[1]: match[2] for line in lines if (match := _NOTE_TEXT.fullmatch(line))}


def marked_wrong(report: Report, signals: list[Signal], names: dict[str, str], verdicts: dict[str, Verdict]) -> list[dict]:
    """Flagged signals he labelled not real, then any other lead he rejected (X20): each shown once, at its real count, with its reason."""
    current = next(result for result in report.sets if result.set_id == report.current_set)
    notes = note_texts()
    by_pair = {(signal.item_id, signal.signal_type): signal for signal in signals}
    rows, seen = [], set()
    for failure in (f for f in current.failures if f.kind == "not_real"):
        signal = by_pair[(failure.item_id, failure.signal_type)]
        lead_id = make_lead_id([signal.signal_id])
        verdict = verdicts.get(lead_id)
        why = verdict.reason if verdict and verdict.reason else notes.get(failure.item_id, f"Labelled {failure.label_decision} before any model ran.")
        rows.append({"merchant": names[signal.account_id], "signal_type": failure.signal_type.value, "quote": signal.quote, "why": why})
        seen.add(lead_id)
    leads = {lead.lead_id: lead for lead in read_leads()}
    for lead_id, verdict in verdicts.items():
        if verdict.action == "reject" and lead_id not in seen and lead_id in leads:
            lead = leads[lead_id]
            rows.append({"merchant": names[lead.account_id], "signal_type": lead.signal_type.value, "quote": lead.quote, "why": verdict.reason})
    return rows


def counts_view(report: Report, signals: list[Signal], names: dict[str, str], verdicts: dict[str, Verdict]) -> dict:
    counts = report.counts
    return {
        "written": f"{report.generated_at:%Y-%m-%d %H:%M} UTC",
        "status": report.status,
        "merchants": f"{counts.merchants_read} of {counts.merchants_shortlisted}",
        "funnel": [[name.replace("_", " "), value] for name, value in counts.funnel.items()],
        "bars": table(bar_rows(counts)),
        "per_type": table(type_table(counts)),
        "flips": f"tier one {counts.flips_tier_one}, tier two {counts.flips_tier_two}",
        "dropped": counts.dropped,
        "first_touch": f"unchanged {counts.first_touch_unchanged}, edited {counts.first_touch_edited}, discarded {counts.first_touch_discarded}",
        "median_seconds": counts.median_seconds_to_verdict,
        "time_source": report.decided_at_source,
        "reversal": f"{fired_text(report.reversal_fired)}: {report.reversal_reason}.",
        "other_sets": [line.removeprefix("- ") for line in other_set_lines(report)],
        "judge_agreement": report.judge_agreement,
        "marked_wrong": marked_wrong(report, signals, names, verdicts),
    }


UNMEASURED = "unmeasured"


def unmeasured_view(signal_set: SignalSet, items: int, xrefs: dict[str, CrossReference], leads: list[Lead]) -> dict:
    """The counts panel for a company nobody has labelled: what was read and found, and no result that needs a label."""
    runs = read_set(signal_set.set_id)
    read = sum(1 for account in runs[0].accounts if not account.no_data)
    passed = sum(1 for row in xrefs.values() if row.result == "pass")
    per_type = [["Signal type", "Tier", "Flagged", "Real, of those flagged", "Found, of those labelled"]]
    per_type += [[kind.value.replace("_", " "), str(SIGNAL_TIER[kind]), str(sum(1 for s in signal_set.signals if s.signal_type == kind)), UNMEASURED, UNMEASURED] for kind in SignalType]
    return {
        "written": f"{max(run.started_at for run in runs):%Y-%m-%d %H:%M} UTC",
        "status": UNMEASURED,
        "merchants": f"{read} of {len(runs[0].accounts)}",
        "funnel": [["merchants read", read], ["items pooled", items], ["signals flagged", len(signal_set.signals)], ["cross reference pass", passed], ["leads", len(leads)]],
        "bars": [["Count", "Result", "Bar", "Reading"]],
        "per_type": per_type,
        "flips": UNMEASURED,
        "dropped": sum(account.dropped for run in runs for account in run.accounts),
        "first_touch": "pending",
        "median_seconds": "pending",
        "time_source": "pending",
        "reversal": "Not measured: nobody has labelled this company's paragraphs.",
        "other_sets": [],
        "judge_agreement": "pending",
        "marked_wrong": [],
    }


def build() -> tuple[str, list[str]]:
    """The file's text, and the verdicts that judged an older draft of a lead still on the page."""
    leads, verdicts = read_leads(), read_verdicts()
    signal_set = SignalSet.model_validate_json((data_dir() / "signals.json").read_bytes())
    measured = set_is_labelled(signal_set.set_id)
    report = Report.model_validate_json((data_dir() / "eval-report.json").read_bytes()) if measured else None
    accounts = {account.account_id: account for account in read_list("accounts.json", Account)}
    names = {account_id: account.name for account_id, account in accounts.items()}
    coverage = load_coverage(data_dir() / "coverage.json")
    xrefs = {row.signal_id: row for row in read_list("crossrefs.json", CrossReference)}
    signals = signal_set.signals
    by_id = {signal.signal_id: signal for signal in signals}
    pool = read_items()
    texts = {item.item_id: item.text for item in pool}
    set_aside = read_list("set-aside.json", SetAside) if (data_dir() / "set-aside.json").exists() else []
    if unknown := {row.lead_id for row in set_aside} - {lead.lead_id for lead in leads}:
        raise ValueError(f"set-aside.json names leads that are not on the page: {sorted(unknown)}")
    rows = [
        lead_row(lead, accounts[lead.account_id], xrefs[lead.signal_ids[0]], find_row(by_id[lead.signal_ids[0]], coverage)[1], by_id[lead.signal_ids[0]], texts[by_id[lead.signal_ids[0]].item_id])
        for lead in leads
    ]  # fmt: skip
    body = {
        "one_line": ONE_LINE.format(merchants=report.counts.merchants_read if report else len(accounts), days=WINDOW_DAYS),
        "record_due_days": RECORD_DUE_DAYS,
        "closed_sets": closed_lists(),
        "leads": rows,
        "verdicts": [verdict.model_dump(mode="json") for verdict in verdicts.values()],
        "set_aside": [row.model_dump(mode="json") for row in set_aside],
        "counts": counts_view(report, signals, names, verdicts) if report else unmeasured_view(signal_set, len(pool), xrefs, leads),
    }
    lines = ",\n".join(f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}" for key, value in body.items())
    on_page = {lead.lead_id: draft_sha256(lead) for lead in leads}
    older = [v.lead_id for v in verdicts.values() if v.lead_id in on_page and v.draft_sha256 != on_page[v.lead_id]]
    return f"window.EXPANSION = {{\n{lines}\n}};\n", older


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="expansion-signals exhibit")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv or [])
    try:
        text, older = build()
    except (Stop, OSError, ValueError, KeyError) as exc:
        print(f"exhibit stopped, nothing written: {exc!r}" if isinstance(exc, KeyError) else f"exhibit stopped, nothing written: {exc}", file=sys.stderr)
        return REFUSED
    path = data_js_path()
    if not args.check:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    problems = [f"a verdict judged an older draft: {lead_id}" for lead_id in older]
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        problems.append(f"{path.name} differs from the JSON files: run expansion-signals exhibit")
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0
