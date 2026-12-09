"""The label page's local server, and the one writer of data/labels.json and data/rule-labels.json.

  expansion-signals serve [--port N]             serves the page on this machine only, at http://127.0.0.1:8765/#label
  expansion-signals serve --second-read          the same page over the held-out paragraphs only, with config/rules.md beside
                                        each type; it writes data/rule-labels.json and leaves labels.json alone

It reads the item pool, the merchant names and the signal list, and nothing a model wrote: this module
imports no model library and answers only the three routes below, so the page cannot show model output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pydantic import ValidationError

from expansion_signals.labels import (
    DECISIONS,
    counts_line,
    labels_path,
    pool_changed,
    pool_record_path,
    pool_sha256,
    read_items,
    read_labels,
    read_rule_labels,
    rule_labels_path,
    unlabelled,
)
from expansion_signals.paths import ROOT, config_dir, data_dir
from expansion_signals.schemas import SIGNAL_TIER, TAXONOMY, Label, SignalType

PAGE = ROOT / "exhibit" / "index.html"
RULES = config_dir() / "rules.md"  # the rule sheet the second read is made against
SECOND_READ_WORDS = {"take": "Take: yes", "decline": "Decline: no", "unsure": "Unsure: ask an account manager"}
DEFAULT_PORT = 8765
MAX_BODY_BYTES = 4096  # one label is about 80 bytes
NONE_KEY = "0"

_save_lock = threading.Lock()


def _table_rows(section: str) -> list[list[str]]:
    """The body rows of the first table under a heading of the signal list."""
    text = TAXONOMY.read_text(encoding="utf-8").split(f"## {section}\n", 1)[1].split("\n## ", 1)[0]
    lines = [line.strip() for line in text.splitlines() if line.lstrip().startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


def closed_sets() -> dict:
    """The keys, types and decisions, written into the page's data so the page never re-spells them."""
    counts_when = [row[3] for row in _table_rows("Signal types")]
    if len(counts_when) != len(SignalType):
        raise ValueError(f"the signal list has {len(counts_when)} rows for {len(SignalType)} types")
    keys = {decision[0].upper(): decision for decision in DECISIONS}
    if len(keys) != len(DECISIONS):
        raise ValueError(f"two decisions share a first letter: {DECISIONS}")
    return {
        "types": [
            {
                "key": str(number),
                "name": signal_type.value,
                "tier": SIGNAL_TIER[signal_type],
                "counts_when": counts_when[number - 1],
            }
            for number, signal_type in enumerate(SignalType, start=1)
        ],
        "none_key": NONE_KEY,
        "decisions": [{"key": key, "name": decision} for key, decision in keys.items()],
        "disqualifiers": [row[0] for row in _table_rows("Disqualifiers")],
    }


def rule_sets() -> dict:
    """The second read's page data: each type's lines and the general rules come from the rule sheet, not the signal list."""
    sets, text = closed_sets(), RULES.read_text(encoding="utf-8")
    general = text.split("## How to call a paragraph\n", 1)[1].split("\n## ", 1)[0]
    blocks = dict(re.findall(r"^### (\S+)\n(.*?)(?=^### |^## |\Z)", text, re.S | re.M))
    for row in sets["types"]:
        lines = dict(re.findall(r"^- ([^:\n]+): (.+)$", blocks.get(row["name"], ""), re.M))
        if not {"Counts", "Does not count"} <= set(lines):
            raise ValueError(f"{RULES.name} needs a `- Counts:` and a `- Does not count:` line under `### {row['name']}`")
        row["counts_when"], row["not_when"] = lines["Counts"], lines["Does not count"]
    return {
        **sets,
        "title": "Second read, against the rule sheet",
        "decisions": [{**decision, "label": SECOND_READ_WORDS[decision["name"]]} for decision in sets["decisions"]],
        "rules_heading": "How to call a paragraph",
        "disqualifiers": [match[1] for line in general.splitlines() if (match := re.match(r"\d+\. (.+)", line.strip()))],
    }


def held_out_ids() -> set[str]:
    path = data_dir() / "held-out.json"
    return set(json.loads(path.read_bytes())) if path.exists() else set()


def _merchant_names() -> dict[str, str]:
    accounts = json.loads((data_dir() / "accounts.json").read_text(encoding="utf-8"))
    return {account["account_id"]: account["name"] for account in accounts}


def label_data(sets: dict, second_read: bool = False) -> dict:
    """What the page needs: for each item only the merchant, the date and the text. The second read sees the held-out items and its own file."""
    names = _merchant_names()
    held = held_out_ids() if second_read else None
    return {
        **sets,
        "items": [
            {
                "item_id": item.item_id,
                "merchant": names.get(item.account_id, item.account_id),
                "date": item.date_hint.isoformat(),
                "text": item.text,
            }
            for item in read_items()
            if held is None or item.item_id in held
        ],
        "labels": {
            label.item_id: {"signal_type": label.signal_type, "decision": label.decision}
            for label in (read_rule_labels() if second_read else read_labels())
        },
    }


def save_label(body: object, second_read: bool = False) -> dict:
    """Validate one label, stamp its time here and not in the browser, replace that item's row. A second read goes to its own file."""
    if not isinstance(body, dict):
        raise ValueError("a label is a JSON object")
    items = read_items()
    if second_read:
        held = held_out_ids()
        items = [item for item in items if item.item_id in held]
    account_ids = {item.item_id: item.account_id for item in items}
    item_id = body.get("item_id")
    if not isinstance(item_id, str) or item_id not in account_ids:
        raise ValueError(f"unknown item_id: {item_id!r}")
    label = Label.model_validate(
        {**body, "account_id": account_ids[item_id], "labelled_at": datetime.now(UTC)}
    )
    with _save_lock:
        if pool_changed():
            raise ValueError("the item pool changed after labelling; sort out the existing labels first")
        if not second_read and not pool_record_path().exists():
            pool_record_path().write_text(pool_sha256() + "\n", encoding="utf-8")
        if second_read:  # the read is made against one sheet: its first save records which, and a changed sheet refuses the rest
            sheet, record = hashlib.sha256(RULES.read_bytes()).hexdigest(), data_dir() / "rule-labels-rules.sha256"
            if not record.exists():
                record.write_text(sheet + "\n", encoding="utf-8")
            elif record.read_text(encoding="utf-8").strip() != sheet:
                raise ValueError(f"{RULES.name} changed after the second read began; start the read again or restore the sheet")
        saved = {existing.item_id: existing for existing in (read_rule_labels() if second_read else read_labels())}
        saved[label.item_id] = label
        rows = [saved[item.item_id] for item in items if item.item_id in saved]
        # A label off the pool is kept, so the gate goes on refusing rather than a save hiding it.
        kept = rows + [row for row_id, row in saved.items() if row_id not in account_ids]
        text = ",\n".join(" " + row.model_dump_json() for row in kept)
        path = rule_labels_path() if second_read else labels_path()
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(f"[\n{text}\n]\n", encoding="utf-8")
        os.replace(temporary, path)
    missing = unlabelled(items, rows)
    print(f"{label.item_id}: {len(rows)} of {len(items)} labelled")
    if not missing:
        print(f"labels complete: {counts_line(rows)}")
    return {"labelled": len(rows), "total": len(items)}


class Handler(BaseHTTPRequestHandler):
    sets: dict = {}
    second_read: bool = False

    def _send(self, status: int, payload: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status: int, value: object) -> None:
        self._send(status, json.dumps(value).encode("utf-8"))

    def _from_this_machine(self) -> bool:
        """Refuse a page that reached us by pointing another name at this address."""
        port = self.server.server_address[1]
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self._send_json(403, {"error": "this server answers only on this machine's own address"})
        return False

    def do_GET(self) -> None:
        if not self._from_this_machine():
            return
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/label-data":
            try:
                self._send_json(200, label_data(self.sets, self.second_read))
            except (OSError, ValueError) as exc:
                self._send_json(500, {"error": str(exc)})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._from_this_machine():
            return
        if self.path != "/save":
            self._send_json(404, {"error": "not found"})
            return
        # A JSON content type makes a browser ask first, so a plain form on another site cannot post here.
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            self._send_json(415, {"error": "send application/json"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send_json(400, {"error": "bad Content-Length"})
            return
        if not 0 <= length <= MAX_BODY_BYTES:
            self._send_json(413, {"error": "bad size"})
            return
        try:
            self._send_json(200, save_label(json.loads(self.rfile.read(length)), self.second_read))
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            self._send_json(400, {"error": problems})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})

    def log_message(self, format: str, *args: object) -> None:
        """Quiet: save_label prints the only lines worth reading."""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="expansion-signals serve")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--second-read", action="store_true")
    args = parser.parse_args(argv)
    try:
        Handler.sets, Handler.second_read = (rule_sets() if args.second_read else closed_sets()), args.second_read
    except (OSError, ValueError, IndexError) as exc:
        print(f"serve stopped: {exc}", file=sys.stderr)
        return 1
    if args.second_read and not held_out_ids():
        print("serve stopped: data/held-out.json names no paragraph for a second read", file=sys.stderr)
        return 1
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"label page: http://127.0.0.1:{args.port}/#label  (writes {rule_labels_path() if args.second_read else labels_path()})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
