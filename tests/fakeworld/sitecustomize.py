"""Loaded by every stage process the chain test starts (it puts this folder on PYTHONPATH): a fictional web and model.

It replaces only what test_tryit already replaces: fetch's opener, address check, robots check and delay, and the
Anthropic client; plus extract's tree check, as the other run tests do. Every company here is fictional, on .example.
"""

from __future__ import annotations

import io
import json
import os
import re
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

if os.environ.get("EXPANSION_FAKE_WORLD") == "1":
    import anthropic

    from expansion_signals import extract, fetch

    DAY = (datetime.now(UTC) - timedelta(days=12)).date().isoformat()
    CUSTOMERS = {  # name, domain, evidence sentence, what it announced
        "Initech": ("initech.example", "Initech runs its weekly reporting on Globex Insights.", "Initech today launched a new data platform for its retail stores, moving all order analytics to one warehouse."),
        "Umbrella Health": ("umbrella-health.example", "Umbrella Health tracks every clinic visit with Globex Insights.", "Umbrella Health today opened a data warehouse that joins records from all of its clinics in one place."),
        "Hooli": ("hooli.example", "Hooli sends its sales reports to every manager with Globex Insights.", "Hooli today moved its billing analytics onto a new data platform built for its cloud business."),
    }

    def html(body: str, links: list[str] = (), published: str | None = None) -> str:
        meta = f'<meta property="article:published_time" content="{published}">' if published else ""
        anchors = "".join(f'<a href="{link}">link</a>' for link in links)
        return f"<html><head>{meta}</head><body>{body}{anchors}</body></html>"

    WEB = {
        "https://www.globex.example/": html("<h1>Globex</h1><p>Globex moves and explains your company's data.</p>", ["/customers", "/products/pipelines", "/products/insights"]),
        "https://www.globex.example/customers": html("".join(f"<p>{c[1]}</p>" for c in CUSTOMERS.values()), [f"https://www.{c[0]}/" for c in CUSTOMERS.values()]),
        "https://www.globex.example/products/pipelines": html("<p>Globex Pipelines moves data from every system a company runs into one warehouse, on a schedule it sets.</p>"),
        "https://www.globex.example/products/insights": html("<p>Globex Insights turns warehouse data into reports that managers read each week.</p>"),
    }
    for name, (domain, _, news) in CUSTOMERS.items():
        slug = re.sub(r"[^a-z]+", "-", news.lower())[:40].strip("-")
        WEB[f"https://www.{domain}/"] = html(f"<h1>{name}</h1><p>Welcome to {name}.</p>", ["/news/"])
        WEB[f"https://www.{domain}/news/"] = html("<p>News</p>", [f"/news/{slug}"])
        WEB[f"https://www.{domain}/news/{slug}"] = html(f"<p>{news}</p>", published=DAY)

    class Response:
        headers = SimpleNamespace(get_content_charset=lambda: "utf-8")

        def __init__(self, url: str):
            if url not in WEB:
                raise fetch.urllib.error.HTTPError(url, 404, "not found", {}, None)
            self.url, self.status, self.stream = url, 200, io.BytesIO(WEB[url].encode())

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, size=-1):
            return self.stream.read(size)

        read1 = read

        def geturl(self):
            return self.url

    fetch.public_opener = lambda *_: SimpleNamespace(open=lambda request, timeout: Response(request.full_url))
    fetch.is_safe_url = lambda url: True
    fetch.robots_allows = lambda url: True
    fetch.crawl_delay_for = lambda url: 0.001
    extract.tree_is_dirty = lambda: False
    extract.code_commit = lambda: "0" * 40

    def answer(body: dict) -> SimpleNamespace:
        return SimpleNamespace(usage=SimpleNamespace(input_tokens=1000, output_tokens=200), stop_reason="end_turn", stop_details=None,
                               model="claude-sonnet-5-5", content=[SimpleNamespace(type="text", text=json.dumps(body))])

    def model(**call) -> SimpleNamespace:
        system, user = call["system"], call["messages"][0]["content"]
        if system.startswith("You read one page of a company's own website and list"):
            return answer({"customers": [{"name": name, "domain": c[0], "quote": c[1], "products_named": ["Globex Insights"]} for name, c in CUSTOMERS.items() if c[1] in user]})
        if system.startswith("You read pages of one company's own website and describe"):
            return answer({"name": "Globex", "what_it_is": "a data software company", "customer_team": "data team",
                           "products": [{"name": "Globex Pipelines", "words": "Moves data from every system into one warehouse.", "quote": "Globex Pipelines moves data from every system a company runs into one warehouse, on a schedule it sets.", "url": "https://www.globex.example/products/pipelines"},
                                        {"name": "Globex Insights", "words": "Reports managers read each week.", "quote": "Globex Insights turns warehouse data into reports that managers read each week.", "url": "https://www.globex.example/products/insights"}],
                           "signals": [{"name": "new_data_platform", "tier": 1, "counts_when": "The customer says it has launched or moved to a new data platform or warehouse.", "keywords": r"\b(data platform|data warehouse|warehouse)\b", "product": "Globex Pipelines"}]})
        if "numbered paragraphs" in system:
            found = re.findall(r"^\[([a-z_]+-\d+)\] \(dated [\d-]+\)\n(.+)$", user, re.M)
            return answer({"signals": [{"item_id": i, "signal_type": "new_data_platform", "quote": text, "reason": "Paragraph 1 states the launch.", "confidence": "high"} for i, text in found], "none_reason": None if found else "nothing"})
        merchant = re.search(r"^Merchant: (.+)$", user, re.M)[1]
        day = re.search(r"^Write the date exactly as: (.+)$", user, re.M)[1]
        product = re.search(r"^Product to raise: (.+)$", user, re.M)[1]
        body = (f"Hello,\n\nDo you have data in many systems to bring together, because {merchant} announced on {day} that it moved to a new data platform?\n\n"
                f"{product} moves that data into one warehouse on a schedule you set. For you, that means one place to read it, rather than a pipeline per system.\n\n"
                f"It sits beside the reporting you already run with us, so would a conversation about it be useful?\n\nYour Globex account manager")
        return answer({"why_now": f"{merchant} announced a new data platform on {day}.", "what_to_check_internally": "Check our records for open conversations; public pages cannot show them.",
                       "meddpicc": {"metrics": "Time to a weekly report.", "decision_criteria": "Not public", "identified_pain": "Data in many systems.", "competition": "None named publicly"},
                       "subject": f"{product} for {merchant}", "body": body})

    anthropic.Anthropic = lambda **_: SimpleNamespace(messages=SimpleNamespace(create=model))
