"""One command from a company's domain reaches the review page, with every lead quoting its customer's own page and no count measured.

Claim: `expansion-signals company` on a fictional vendor, run through the real entry point and every real stage in its own process,
writes at least three leads whose quotes are whole sentences of the items they name, and a review page whose counts read
"unmeasured". Fails when any stage drops or renames a field the next one reads. Fakes: the web and the model only
(tests/fakeworld/sitecustomize.py), at the names test_tryit replaces.
"""

from __future__ import annotations

import json
from pathlib import Path

from expansion_signals.guard import verify_quote
from expansion_signals.run import main

FAKES = Path(__file__).parent / "fakeworld"


def test_company_chain_reaches_leads(tmp_path: Path, monkeypatch):
    home = tmp_path / "globex"
    monkeypatch.delenv("EXPANSION_DATA", raising=False)
    monkeypatch.setenv("EXPANSION_HOME", str(home))
    monkeypatch.setenv("EXPANSION_FAKE_WORLD", "1")
    monkeypatch.setenv("PYTHONPATH", str(FAKES))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")

    stopped_for_a_person = main(["company", "globex.example", "--max-usd", "1"])
    profile = json.loads((home / "data" / "profile.json").read_text())
    finished = main(["company", "globex.example", "--max-usd", "1", "--confirm"])

    leads = json.loads((home / "data" / "leads.json").read_text())
    items = {item["item_id"]: item["text"] for item in json.loads((home / "data" / "items.json").read_text())}
    signals = {s["signal_id"]: s for s in json.loads((home / "data" / "signals.json").read_text())["signals"]}
    page = (home / "exhibit" / "data.js").read_text()
    counts = json.loads(page[page.index("{") : page.rindex("}") + 1])["counts"]
    assert (stopped_for_a_person, profile["confirmed"], finished) == (0, False, 0)
    assert len(leads) >= 3
    assert [lead["lead_id"] for lead in leads if not verify_quote(lead["quote"], items[signals[lead["signal_ids"][0]]["item_id"]])] == []
    assert counts["status"] == "unmeasured"
