"""A key reaching its usage limit part-way through must not empty the data files through extract, ensemble, xref and draft."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2 as httpx  # what the Anthropic SDK 1.x builds its responses with

from expansion_signals.run import main

KEPT = ("signals.json", "crossrefs.json", "leads.json")


def _limit_error() -> anthropic.BadRequestError:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.BadRequestError("You have reached your specified API usage limits.", response=httpx.Response(400, request=request), body=None)


def _answer_with_no_signal() -> SimpleNamespace:
    text = json.dumps({"signals": [], "none_reason": "nothing here"})
    return SimpleNamespace(
        usage=SimpleNamespace(input_tokens=1000, output_tokens=100), stop_reason="end_turn", stop_details=None,
        model="claude-sonnet-5-5", content=[SimpleNamespace(type="text", text=text)],
    )


def test_used_up_limit_changes_no_data_file(fixture_data: Path, monkeypatch, capsys):
    data = fixture_data
    for path in (data / "runs").glob("run-*.json"):  # what a re-run after a prompt fix does first: a set's run files are written once
        path.unlink()
    before = {name: (data / name).read_bytes() for name in KEPT}
    calls = []

    def one_answer_then_the_limit(**_):
        calls.append(1)
        if len(calls) == 1:
            return _answer_with_no_signal()
        raise _limit_error()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    monkeypatch.setattr("anthropic.Anthropic", lambda **_: SimpleNamespace(messages=SimpleNamespace(create=one_answer_then_the_limit)))
    monkeypatch.setattr("expansion_signals.extract.refusal", lambda: [])  # the labels gate has its own test; a growing pool must not fail this one
    monkeypatch.setattr("expansion_signals.extract.tree_is_dirty", lambda: False)
    monkeypatch.setattr("expansion_signals.extract.code_commit", lambda: "0" * 40)

    extract_status = main(["extract", "--max-usd", "5"])
    extract_calls = len(calls)
    ensemble_status = main(["ensemble"])
    xref_status = main(["xref", "--signals"])
    draft_status = main(["draft", "--max-usd", "1"])
    draft_calls = len(calls) - extract_calls

    runs_written = sorted(path.name for path in (data / "runs").glob("run-*.json"))
    after = {name: (data / name).read_bytes() for name in KEPT}
    assert (extract_status, extract_calls, runs_written) == (1, 2, ["run-1.json"])
    assert (ensemble_status, xref_status, draft_status, draft_calls) == (1, 1, 1, 0)
    assert capsys.readouterr().err.count("is not the union of the run files") == 2  # xref and draft, not a stale coverage table
    assert after == before
