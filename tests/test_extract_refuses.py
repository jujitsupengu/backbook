"""Holds Q5 of the plan: the counts mean nothing if the model can run before the labels are finished."""

from __future__ import annotations

import json
import re

from expansion_signals.run import main

REFUSED = 3  # written here, not imported: never the 2 of an unknown subcommand, and importing extract
# before the fake is in place would let `from anthropic import Anthropic` keep the real client


def _item(item_id: str) -> dict:
    return {
        "account_id": "shop",
        "item_id": item_id,
        "source_url": "https://shop.example/news",
        "fetched_at": "2026-11-04T10:00:00Z",
        "date_hint": "2026-10-01",
        "text": "Shop has launched in Brazil.",
    }


def _label(item_id: str) -> dict:
    return {
        "account_id": "shop",
        "item_id": item_id,
        "signal_type": "new_country",
        "decision": "take",
        "labelled_at": "2026-11-04T11:00:00Z",
    }


def test_extract_refuses_until_labels_complete(tmp_path, monkeypatch, capsys):
    (tmp_path / "items.json").write_text(json.dumps([_item("shop-01"), _item("shop-02"), _item("shop-03")]))
    (tmp_path / "labels.json").write_text(json.dumps([_label("shop-01"), _label("shop-03")]))
    (tmp_path / "accounts.json").write_text("[]")  # so with the gate gone this fails on its assertion, not on a missing file
    monkeypatch.setenv("EXPANSION_DATA", str(tmp_path))
    clients = []
    monkeypatch.setattr("anthropic.Anthropic", lambda *args, **kwargs: clients.append(args))

    status = main(["extract"])

    named = re.findall(r"shop-\d\d", capsys.readouterr().err)
    runs = list((tmp_path / "runs").glob("*"))
    assert (status, named, runs, clients) == (REFUSED, ["shop-02"], [], [])
