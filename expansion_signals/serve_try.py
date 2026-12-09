"""The try page's server. The same `app` runs on Vercel (api/try.py) and on this machine.

  expansion-signals serve_try [--port N]    serves the try page at http://127.0.0.1:8766/, using ANTHROPIC_API_KEY from the environment

GET /api/try gives the page its stages and merchant list, so nothing is written twice. POST /api/try runs one merchant
and answers one JSON line each time a stage moves, then the record. This is not `expansion-signals serve`, the label page's
server, because that one promises it imports no model library.
"""

from __future__ import annotations

import argparse
import json
import os
import socketserver
import sys
from collections.abc import Iterable, Iterator
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

from pydantic import ValidationError

from expansion_signals import draft as draft_stage
from expansion_signals import extract as extract_stage
from expansion_signals.exhibit import RECORD_DUE_DAYS, closed_lists, lead_row
from expansion_signals.ensemble import DEFAULT_MODEL
from expansion_signals.extract import PRICE_PER_MTOK
from expansion_signals.paths import ROOT, data_dir
from expansion_signals.probe import WINDOW_DAYS
from expansion_signals.schemas import Signal
from expansion_signals.serve import closed_sets
from expansion_signals.tryit import MAX_COUNTS_WHEN_CHARS, MAX_NAME_CHARS, MAX_PASTED_CHARS, MAX_PROMPT_CHARS, STAGE_WORDS, products_are_from_story, RunRecord, RunRequest, StageLine, _account, run_one
from expansion_signals.xref import find_row, load_coverage, read_accounts

MAX_BODY_BYTES = 200_000
STATIC = {"/": "try.html", "/try.html": "try.html", "/index.html": "index.html", "/data.js": "data.js"}  # for this machine only; Vercel serves these itself
TYPES = {"html": "text/html; charset=utf-8", "js": "text/javascript; charset=utf-8"}
EXAMPLES = ("contoso_travel", "fabrikam_market")  # both read 13 pages or fewer and had a lead when chosen
REPO_URL = "https://github.com/jujitsupengu/expansion_signals"
ON_THIS_MACHINE = {"yes": False, "port": 0, "ask_key": False}  # set by main(), never on Vercel: only here can the page hand over a key, and it stays in this process's memory
PRODUCT_CHOICES = ("Acquiring", "Smart Approvals", "Fraud Detection", "Payouts", "Token Vault", "Authentication", "Agentic Commerce")


def config() -> dict:
    accounts = read_accounts()
    known = {account_id: {"name": a.name, "press_url": a.links[0].url, "products": a.products_in_use} for account_id, a in accounts.items() if a.links and a.kept}
    return {"stages": STAGE_WORDS, "examples": EXAMPLES, "known": known, "product_choices": PRODUCT_CHOICES, "window_days": WINDOW_DAYS, "repo_url": REPO_URL, "max_pasted_chars": MAX_PASTED_CHARS, "max_name_chars": MAX_NAME_CHARS,
        "needs_key": ON_THIS_MACHINE["ask_key"],
        "settings": {
            "models": list(PRICE_PER_MTOK), "model": DEFAULT_MODEL, "prompts_editable": ON_THIS_MACHINE["yes"], "extract_prompt": extract_stage.SYSTEM, "draft_prompt": draft_stage.SYSTEM,
            "types": [{"name": row["name"], "counts_when": row["counts_when"]} for row in closed_sets()["types"]],
            "max_prompt_chars": MAX_PROMPT_CHARS, "max_counts_when_chars": MAX_COUNTS_WHEN_CHARS,
        },
    }


def review_data(record: RunRecord) -> dict:
    """What the review page reads, in the shape `expansion-signals exhibit` writes, with no counts: one pass has nothing to count against."""
    rows = []
    if record.leads:
        account = _account(record.request, record.started_at)
        coverage = load_coverage(data_dir() / "coverage.json")
        signals: dict[str, Signal] = {signal.signal_id: signal for signal in record.signals}
        xrefs = {xref.signal_id: xref for xref in record.crossrefs}
        texts = {item.item_id: item.text for item in record.items}
        for lead in record.leads:
            signal = signals[lead.signal_ids[0]]
            rows.append(lead_row(lead, account, xrefs[signal.signal_id], find_row(signal, coverage)[1], signal, texts[signal.item_id]))
    sets = closed_lists()
    for row in sets["signal_types"]:  # the wording this run was told, on the page that explains it
        row["counts_when"] = record.request.counts_when.get(row["name"], row["counts_when"])
    return {
        "one_line": (
            f"One pass over the pasted text for {record.merchant}, with no accuracy score." if record.request.pasted_text
            else f"One pass over {record.merchant}'s public pages, {WINDOW_DAYS} days of its own press, with no accuracy score."
        ),
        "record_due_days": RECORD_DUE_DAYS,
        "closed_sets": sets,
        "products_from_visitor": not products_are_from_story(record.request),
        "leads": rows,
        "verdicts": [],
        "counts": None,
    }


def _stream(request: RunRequest) -> Iterator[bytes]:
    """The last line is a record, or nothing, which the page reads as a stopped run. An unexpected error's text goes nowhere: it could hold anything."""
    try:
        for step in run_one(request):
            if isinstance(step, StageLine):
                yield (json.dumps({"line": step.model_dump(mode="json")}) + "\n").encode()
            else:
                try:
                    review = review_data(step)
                except Exception as exc:  # noqa: BLE001  the record was paid for, so it still goes to the visitor
                    print(f"try review stopped: {type(exc).__name__}", file=sys.stderr)
                    review = None
                yield (json.dumps({"record": step.model_dump(mode="json"), "review": review}) + "\n").encode()
    except Exception as exc:  # noqa: BLE001
        print(f"try run stopped: {type(exc).__name__}", file=sys.stderr)


def _answer(start_response, status: str, kind: str, body: bytes | Iterable[bytes]) -> Iterable[bytes]:
    start_response(status, [("Content-Type", kind), ("Cache-Control", "no-store"), ("X-Accel-Buffering", "no")])
    return [body] if isinstance(body, bytes) else body


def app(environ: dict, start_response) -> Iterable[bytes]:
    path, method = environ.get("PATH_INFO", "/"), environ.get("REQUEST_METHOD", "GET")
    if ON_THIS_MACHINE["yes"] and environ.get("HTTP_HOST") not in (f"127.0.0.1:{ON_THIS_MACHINE['port']}", f"localhost:{ON_THIS_MACHINE['port']}"):
        return _answer(start_response, "403 Forbidden", "application/json", b'{"error": "wrong_host"}')  # a page elsewhere whose name now points here must not reach this machine's key
    if path == "/api/try" and method == "GET":
        return _answer(start_response, "200 OK", "application/json", json.dumps(config()).encode())
    if path == "/api/try" and method == "POST":
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
            if not 0 < length <= MAX_BODY_BYTES or environ.get("CONTENT_TYPE") != "application/json":  # another site's plain form cannot send this type, so it cannot spend a run
                raise ValueError
            request = RunRequest.model_validate_json(environ["wsgi.input"].read(length))
            if not ON_THIS_MACHINE["yes"] and (request.extract_prompt or request.draft_prompt):  # a whole prompt on the owner's key, with no password, is a free model for anyone
                raise ValueError
        except (ValueError, ValidationError):
            return _answer(start_response, "400 Bad Request", "application/json", b'{"error": "bad_request"}')
        return _answer(start_response, "200 OK", "application/x-ndjson", _stream(request))
    if path == "/api/key" and method == "POST" and ON_THIS_MACHINE["yes"] and environ.get("CONTENT_TYPE") == "application/json":
        try:
            os.environ["ANTHROPIC_API_KEY"] = str(json.loads(environ["wsgi.input"].read(min(int(environ.get("CONTENT_LENGTH") or 0), 1000)))["key"]).strip()
        except (ValueError, KeyError, TypeError):
            return _answer(start_response, "400 Bad Request", "application/json", b'{"error": "bad_request"}')
        return _answer(start_response, "200 OK", "application/json", b'{"ok": true}')
    if method == "GET" and path in STATIC:
        name = STATIC[path]
        return _answer(start_response, "200 OK", TYPES[name.rsplit(".", 1)[-1]], (ROOT / "exhibit" / name).read_bytes())
    return _answer(start_response, "404 Not Found", "application/json", b'{"error": "not_found"}')


class _Threaded(socketserver.ThreadingMixIn, WSGIServer):
    daemon_threads = True


class _Quiet(WSGIRequestHandler):
    def log_message(self, *_):  # no link or setting goes to a log
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="expansion-signals serve_try")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    ON_THIS_MACHINE.update(yes=True, port=args.port, ask_key=not os.environ.get("ANTHROPIC_API_KEY"))
    with make_server("127.0.0.1", args.port, app, server_class=_Threaded, handler_class=_Quiet) as server:
        print(f"the try page is at http://127.0.0.1:{args.port}/ (Ctrl-C to stop)")
        server.serve_forever()
    return 0
