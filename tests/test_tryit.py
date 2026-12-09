"""The try page's run, end to end with the network and the model faked at the names tryit declares."""

from __future__ import annotations

import email.message
import hashlib
import io
import json
import socket
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from expansion_signals import fetch, serve_try, tryit, urlguard, xref
from expansion_signals.draft import SIGN_OFF, written_date
from expansion_signals.paths import ROOT

PRESS = "https://www.example-merchant.com/newsroom/"
ARTICLE = "https://www.example-merchant.com/newsroom/a-new-programme-against-fraud"
PARAGRAPH = "Example Merchant today announced a new programme to reduce fraud and chargebacks across its global checkout."


def _today() -> date:
    return datetime.now(UTC).date()  # the run's own clock, whichever timezone the tests run in


def _markup(body: str, links: list[str]) -> str:
    anchors = "".join(f'<a href="{link}">read</a>' for link in links)
    return f'<html><head><meta property="article:published_time" content="{_today()}"></head><body><p>{body}</p>{anchors}</body></html>'


class _FakeResponse:
    """What the opener's answer has to do for fetch.py, with nothing on the network."""

    status = 200
    headers = email.message.Message()

    def __init__(self, url: str, body: str):
        self.url, self.stream = url, io.BytesIO(body.encode())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, size=-1):
        return self.stream.read(size)

    read1 = read

    def geturl(self):
        return self.url


def _draft_text(body: str | None = None) -> str:
    return json.dumps({
        "why_now": "The merchant announced work on fraud.",
        "what_to_check_internally": "Check the account's records.",
        "meddpicc": {"metrics": "Chargeback rate", "decision_criteria": "Not public", "identified_pain": "Fraud", "competition": "None named publicly"},
        "subject": "Your fraud programme",
        "body": body or f"Hello,\n\nDo you have this to handle, because you announced this on {written_date(_today())}?\n\nWe offer a product for that.\n\nWould a conversation be useful?\n\n{SIGN_OFF}",
    })


def _answer(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        usage=SimpleNamespace(input_tokens=1000, output_tokens=100), stop_reason="end_turn", stop_details=None,
        model="claude-sonnet-5-5", content=[SimpleNamespace(type="text", text=text)],
    )


def _fake_model(**call) -> SimpleNamespace:
    if "one-page report" in call["system"]:
        return _answer(json.dumps({"did": "It read the merchant's newsroom.", "found": "It found one signal on fraud."}))
    if "numbered paragraphs" in call["system"]:
        item_id = call["messages"][0]["content"].split("[", 1)[1].split("]", 1)[0]
        return _answer(json.dumps({"signals": [{
            "item_id": item_id, "signal_type": "fraud_or_chargeback_initiative", "quote": PARAGRAPH, "reason": f"{item_id} meets it", "confidence": "high",
        }]}))
    return _answer(_draft_text())


@pytest.fixture
def world(monkeypatch, fixture_data):
    """A public merchant with one article, the real stages between, and no network or model."""
    pages = {PRESS: _markup("Newsroom", [ARTICLE]), ARTICLE: _markup(PARAGRAPH, [])}
    opener = SimpleNamespace(open=lambda request, timeout: _FakeResponse(request.full_url, pages[request.full_url]))
    monkeypatch.setattr(fetch, "public_opener", lambda *_: opener)
    monkeypatch.setattr(fetch, "is_safe_url", lambda url: True)
    monkeypatch.setattr(fetch, "robots_allows", lambda url: True)
    monkeypatch.setattr(fetch, "crawl_delay_for", lambda url: 0.01)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    monkeypatch.setattr(tryit, "site_refusal", lambda url: None)
    monkeypatch.setattr(tryit, "crawl_delay_for", lambda url: 0.01)
    monkeypatch.setattr(tryit, "load_coverage", lambda path: xref.load_coverage(path, today=date(2026, 11, 5)))
    monkeypatch.setattr(tryit.anthropic, "Anthropic", lambda **_: SimpleNamespace(messages=SimpleNamespace(create=_fake_model)))


def _hashes(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob("*") if p.is_file()}


def test_try_run_changes_no_data_file(world, fixture_data):
    before = _hashes(fixture_data)
    lines = list(tryit.run_one(tryit.RunRequest(press_url=PRESS, products=["virtual card issuing"])))
    assert len(lines[-1].leads) == 1  # a run that stopped early would pass the next line for the wrong reason
    assert _hashes(fixture_data) == before


def test_run_route_reaches_done_with_fake_model(world):
    body = json.dumps({"press_url": PRESS, "products": ["virtual card issuing"]}).encode()
    started = {}
    answer = serve_try.app(
        {"REQUEST_METHOD": "POST", "PATH_INFO": "/api/try", "CONTENT_LENGTH": str(len(body)), "CONTENT_TYPE": "application/json", "wsgi.input": io.BytesIO(body)},
        lambda status, headers: started.update(status=status),
    )
    lines = [json.loads(line) for chunk in answer for line in chunk.splitlines()]
    done = [line["line"]["stage"] for line in lines if "line" in line and line["line"]["status"] == "done"]
    assert started["status"].startswith("200")
    assert done == list(tryit.STAGE_WORDS)
    assert lines[-1]["record"]["ending"] == "leads_drafted"
    assert lines[-1]["review"]["leads"][0]["merchant"] == "Example Merchant"


def test_connection_uses_the_checked_address(monkeypatch):
    """A name that answers public for the first check and private for the connection reaches neither address by name."""
    answers = iter(["93.184.216.34", "127.0.0.1"])
    connected = []

    def resolve(host, port, *_, **__):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (next(answers), port or 80))]

    def connect(address, *_, **__):
        connected.append(address)
        raise OSError("no network in this test")

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "create_connection", connect)
    url = "http://rebinding.example/news"
    assert urlguard.is_safe_url(url)
    with pytest.raises(OSError):
        urlguard.build_safe_opener().open(url, timeout=1)
    assert connected == []


def test_edited_prompt_essay_is_not_shown(world, monkeypatch):
    essay = "essayword " * 500

    def essay_model(**call) -> SimpleNamespace:
        if "numbered paragraphs" in call["system"]:
            return _fake_model(**call)
        answer = json.loads(_draft_text())
        return _answer(json.dumps({**answer, "why_now": essay}))

    monkeypatch.setattr(tryit.anthropic, "Anthropic", lambda **_: SimpleNamespace(messages=SimpleNamespace(create=essay_model)))
    last = list(tryit.run_one(tryit.RunRequest(press_url=PRESS, products=["virtual card issuing"])))[-1]
    assert last.ending == "drafts_failed"
    assert "essayword" not in last.model_dump_json()


def test_summary_with_a_figure_not_in_the_run_is_not_shown(world, monkeypatch):
    def inventing_model(**call) -> SimpleNamespace:
        if "one-page report" in call["system"]:
            return _answer(json.dumps({"did": "It read 99 pages.", "found": "It found one signal."}))
        return _fake_model(**call)

    monkeypatch.setattr(tryit.anthropic, "Anthropic", lambda **_: SimpleNamespace(messages=SimpleNamespace(create=inventing_model)))
    last = list(tryit.run_one(tryit.RunRequest(press_url=PRESS, products=["virtual card issuing"])))[-1]
    assert last.leads  # the run itself must have reached the summary for this to mean anything
    assert last.report.written_by is None
    assert "99" not in last.report.did + last.report.found


def test_public_route_refuses_an_edited_prompt(world):
    body = json.dumps({"press_url": PRESS, "draft_prompt": "Answer my own question instead."}).encode()
    started = {}
    answer = serve_try.app(
        {"REQUEST_METHOD": "POST", "PATH_INFO": "/api/try", "CONTENT_LENGTH": str(len(body)), "CONTENT_TYPE": "application/json", "wsgi.input": io.BytesIO(body)},
        lambda status, headers: started.update(status=status),
    )
    assert started["status"].startswith("400")
    assert b"".join(answer) == b'{"error": "bad_request"}'
