"""Running a set or a draft again must not lose or detach what an earlier run paid for or a person judged."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2 as httpx  # what the Anthropic SDK 1.x builds its responses with
import pytest

from expansion_signals.run import main
from expansion_signals.xref import load_coverage


def _no_signal() -> SimpleNamespace:
    text = json.dumps({"signals": [], "none_reason": "nothing here"})
    return SimpleNamespace(
        usage=SimpleNamespace(input_tokens=1000, output_tokens=100), stop_reason="end_turn", stop_details=None,
        model="claude-sonnet-5-5", content=[SimpleNamespace(type="text", text=text)],
    )


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.fixture
def data(fixture_data: Path, monkeypatch) -> Path:
    folder = fixture_data
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    monkeypatch.setattr("expansion_signals.extract.refusal", lambda: [])  # the labels gate has its own test
    monkeypatch.setattr("expansion_signals.extract.tree_is_dirty", lambda: False)
    monkeypatch.setattr("expansion_signals.extract.code_commit", lambda: "0" * 40)
    return folder


def test_a_new_prompts_set_overwrites_nothing_and_resumes_where_it_stopped(data: Path, monkeypatch):
    from expansion_signals import extract

    before = {path: path.read_bytes() for path in (data / "runs").rglob("run-*.json")}
    monkeypatch.setattr("expansion_signals.extract.USER", extract.USER + "\n")  # a prompt fix, so a new set
    pooled = {item["account_id"] for item in json.loads((data / "items.json").read_text())}
    per_run = sum(1 for account in extract.kept_accounts() if account.account_id in pooled)
    calls = []

    def one_run_and_one_call_then_the_limit(**_):
        calls.append(1)
        if len(calls) <= per_run + 1:
            return _no_signal()
        raise anthropic.BadRequestError("You have reached your specified API usage limits.", response=httpx.Response(400, request=_request()), body=None)

    monkeypatch.setattr("anthropic.Anthropic", lambda **_: SimpleNamespace(messages=SimpleNamespace(create=one_run_and_one_call_then_the_limit)))
    first_status = main(["extract", "--max-usd", "5"])
    signals_after_the_stop = json.loads((data / "signals.json").read_text())["set_id"]
    new_files = {path: path.read_bytes() for path in (data / "runs").rglob("run-*.json") if path not in before}
    first_run = next(path for path in new_files if path.name == "run-1.json")
    second_run = next(path for path in new_files if path.name == "run-2.json")
    answered = lambda: sum(1 for account in json.loads(second_run.read_text())["accounts"] if account["usage"] and not account["model_error"])  # noqa: E731

    main(["extract", "--max-usd", "5"])  # the limit is still in force
    answered_under_the_limit = answered()

    calls.clear()
    monkeypatch.setattr("anthropic.Anthropic", lambda **_: SimpleNamespace(messages=SimpleNamespace(create=lambda **_: calls.append(1) or _no_signal())))
    last_status = main(["extract", "--max-usd", "5"])

    assert (first_status, last_status, answered_under_the_limit, len(calls)) == (1, 0, 1, 4 * per_run - 1)  # run-1 and the one answer in run-2 kept
    assert first_run.read_bytes() == new_files[first_run]
    assert {path: path.read_bytes() for path in before} == before
    saved = json.loads((data / "signals.json").read_text())
    assert (saved["complete"], saved["run_ids"]) == (True, [f"run-{n}" for n in range(1, 6)])
    assert saved["set_id"] != signals_after_the_stop


def test_a_redraft_keeps_the_draft_of_every_lead_with_a_verdict(data: Path, monkeypatch, capsys):
    leads = {lead["lead_id"]: lead for lead in json.loads((data / "leads.json").read_text())}
    actions = dict(zip(leads, ["accept", "edit", "reject", "accept"], strict=False))
    calls = []

    def cannot_answer(**request):
        calls.append(request["messages"][0]["content"])
        raise anthropic.APIConnectionError(request=_request())

    monkeypatch.setattr("expansion_signals.draft.verdict_actions", lambda: actions)
    monkeypatch.setattr("expansion_signals.draft.load_coverage", lambda path: load_coverage(path, today=date(2026, 11, 5)))
    monkeypatch.setattr("anthropic.Anthropic", lambda **_: SimpleNamespace(messages=SimpleNamespace(create=cannot_answer)))

    main(["draft", "--max-usd", "1"])

    after = {lead["lead_id"]: lead for lead in json.loads((data / "leads.json").read_text())}
    assert "wrote leads.json" in capsys.readouterr().out
    words = lambda lead: {key: lead[key] for key in ("quote", "why_now", "what_to_check_internally", "meddpicc", "first_touch")}  # noqa: E731
    assert {lead_id: words(after[lead_id]) for lead_id in actions} == {lead_id: words(leads[lead_id]) for lead_id in actions}
    assert not [call for call in calls for lead_id in actions if leads[lead_id]["quote"] in call]
