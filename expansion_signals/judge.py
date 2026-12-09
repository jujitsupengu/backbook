"""Score each lead with a second vendor's model against a written guide. Compared with verdicts, never used as truth.

  expansion-signals judge --dry-run                                               prints the guide and what would be scored; no key, no call
  expansion-signals judge --model M --max-usd CAP --price-in P --price-out P      one call per lead, writes data/judge.json

The tool's extractor and drafter are Claude models, so the judge never is: it is DeepSeek's, the labeller's choice
on 5 November 2026. It sees the lead and the paragraph it came from, and no label or verdict. A lead that
already has a current row is not paid for twice; --again scores every lead, as a different model needs. eval.py reads the file and compares;
it never calls out. Key: read from DEEPSEEK_API_KEY, never printed or written.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.request

from expansion_signals.ensemble import write_records
from expansion_signals.eval import JUDGE_GUIDE, JudgeFile, judge_path, lead_sha256, read_judge_file, read_leads
from expansion_signals.labels import read_items
from expansion_signals.schemas import TAXONOMY, JudgeRow, Lead, Record, positive_cap
from expansion_signals.vendor import VENDOR

BASE_URL = "https://api.deepseek.com"
MAX_OUTPUT_TOKENS = 8000  # a score and one sentence need far less; this model thinks first by default, which is taken to count against this
TIMEOUT_SECONDS = 180  # one short answer after thinking, which can take a minute or more
CHARS_PER_TOKEN_HIGH_GUESS = 3  # English runs nearer 4, so the cap's worst case errs on the high side



class JudgeInput(Record):
    """What the judge reads for one lead."""

    lead_id: str
    merchant: str
    signal_type: str
    tier: int
    product: str
    paragraph: str
    quote: str
    source_url: str
    signal_date: str
    why_now: str
    what_to_check_internally: str
    first_touch_subject: str
    first_touch_body: str


class JudgeFailed(Exception):
    """This lead's call gave no usable score. Its row stays missing and the next run scores it."""


def guide() -> str:
    text = TAXONOMY.read_text(encoding="utf-8")
    return JUDGE_GUIDE.read_text(encoding="utf-8").strip().format(
        taxonomy=text[text.index("## Signal types") : text.index("## Ideal customer")].strip(), vendor=VENDOR.name, what_it_is=VENDOR.what_it_is
    )


def judge_input(lead: Lead, texts: dict[str, str]) -> JudgeInput:
    paragraphs = [texts[signal_id.split(":")[1]] for signal_id in lead.signal_ids]
    return JudgeInput(
        lead_id=lead.lead_id, merchant=lead.account_id, signal_type=lead.signal_type.value, tier=lead.tier, product=lead.product,
        paragraph="\n\n".join(paragraphs), quote=lead.quote, source_url=lead.source_url, signal_date=lead.signal_date.isoformat(),
        why_now=lead.why_now, what_to_check_internally=lead.what_to_check_internally,
        first_touch_subject=lead.first_touch.subject, first_touch_body=lead.first_touch.body,
    )  # fmt: skip


def parse_answer(raw: str) -> dict:
    """The first JSON object in the answer. Strict: a loud failure is better than a silent mis-score."""
    try:
        answer = json.loads(raw.strip())
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise JudgeFailed("the answer held no JSON object") from None
        try:
            answer = json.loads(match[0])
        except json.JSONDecodeError as exc:
            raise JudgeFailed("the answer held no readable JSON object") from exc
    if not isinstance(answer, dict):
        raise JudgeFailed("the answer was not a JSON object")
    return answer


def post(base_url: str, body: dict, key: str) -> dict:
    """One call. An error reports the status and the vendor's error code only: a vendor's message can echo part of the key."""
    request = urllib.request.Request(
        f"{base_url}/chat/completions", data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as exc:
        try:
            code = json.load(exc).get("error", {}).get("code")
        except (ValueError, AttributeError):
            code = None
        raise JudgeFailed(f"the service answered {exc.code}, error code {code}") from None
    except (OSError, http.client.HTTPException, ValueError) as exc:  # a refused or dropped connection, a timeout, a body cut short or not JSON
        raise JudgeFailed(f"no usable answer from the service: {type(exc).__name__}: {getattr(exc, 'reason', exc)}") from None
    if not isinstance(reply, dict):
        raise JudgeFailed("the reply was not a JSON object")
    return reply


class Spend:
    """Running cost of this command. It counts a call the moment the reply arrives, so an unusable answer is still paid for."""

    def __init__(self, cap: float, price_in: float, price_out: float):
        self.cap, self.price_in, self.price_out, self.dollars = cap, price_in, price_out, 0.0

    def add(self, usage: dict) -> None:
        self.dollars += (usage.get("prompt_tokens", 0) * self.price_in + usage.get("completion_tokens", 0) * self.price_out) / 1e6

    def worst_next(self, given: JudgeInput) -> float:
        return (len(guide()) + len(given.model_dump_json())) / CHARS_PER_TOKEN_HIGH_GUESS * self.price_in / 1e6 + MAX_OUTPUT_TOKENS * self.price_out / 1e6


def judge_lead(given: JudgeInput, model: str, base_url: str, key: str, spend: Spend) -> JudgeRow:
    reply = post(base_url, {
        "model": model,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": guide()}, {"role": "user", "content": given.model_dump_json(indent=1)}],
    }, key)  # fmt: skip
    spend.add(reply.get("usage") or {})
    try:
        choice = reply["choices"][0]
        content = choice["message"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise JudgeFailed("the reply did not have the expected shape") from exc
    if choice.get("finish_reason") == "length":
        raise JudgeFailed(f"cut off at {MAX_OUTPUT_TOKENS} tokens")
    answer = parse_answer(content)
    try:
        row = JudgeRow(lead_id=given.lead_id, model=reply.get("model", model), score=answer.get("score"), reason=str(answer.get("reason") or "").strip())
    except ValueError as exc:
        raise JudgeFailed(f"the score does not fit 1 to 10: {answer.get('score')!r}") from exc
    if not row.reason:
        raise JudgeFailed("the answer gave no reason")
    return row


def write_judge_file(saved: JudgeFile, leads: list[Lead]) -> None:
    """Rows in lead order, one compact line each."""
    order = {lead.lead_id: index for index, lead in enumerate(leads)}
    rows = sorted(saved.rows, key=lambda row: order.get(row.lead_id, len(order)))
    write_records(judge_path(), {"scored": saved.scored}, "rows", [row.model_dump(mode="json") for row in rows])


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="expansion-signals judge")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--price-in", type=float, help="US dollars per million tokens in")
    parser.add_argument("--price-out", type=float, help="US dollars per million tokens out")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--again", action="store_true", help="score every lead, even one with a current row")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or [])
    leads = read_leads()
    texts = {item.item_id: item.text for item in read_items()}
    saved = read_judge_file()
    todo = [lead for lead in leads if args.again or saved.scored.get(lead.lead_id) != lead_sha256(lead, texts)]
    if args.model and not args.again and (others := sorted({row.model for row in saved.rows} - {args.model})):
        print(f"rows scored by {others} stay unless you pass --again")
    print(f"{len(leads)} leads, {len(todo)} to score")
    if args.dry_run:
        print(f"--- guide ---\n{guide()}")
        return 0
    if None in (args.model, args.max_usd, args.price_in, args.price_out):
        print("a paid run needs --model, --max-usd, --price-in and --price-out", file=sys.stderr)
        return 2
    if not all(positive_cap(value) for value in (args.max_usd, args.price_in, args.price_out)):
        print("--max-usd, --price-in and --price-out must be positive numbers", file=sys.stderr)
        return 2
    if "claude" in args.model.lower():
        print("the judge comes from a second vendor, so it is never a Claude model", file=sys.stderr)
        return 2
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        print("DEEPSEEK_API_KEY is not set for this command", file=sys.stderr)
        return 2

    spend, failed = Spend(args.max_usd, args.price_in, args.price_out), []
    for lead in todo:
        given = judge_input(lead, texts)
        if spend.dollars + spend.worst_next(given) > spend.cap:
            print(f"spend cap ${spend.cap:.2f}: spent ${spend.dollars:.4f}, and the next call could cost ${spend.worst_next(given):.4f}; {lead.lead_id} not scored", file=sys.stderr)
            failed.append(lead.lead_id)
            continue
        try:
            row = judge_lead(given, args.model, args.base_url, key, spend)
        except JudgeFailed as exc:
            print(f"{lead.lead_id}: {exc}", file=sys.stderr)
            failed.append(lead.lead_id)
            continue
        saved = JudgeFile(scored={**saved.scored, lead.lead_id: lead_sha256(lead, texts)}, rows=[r for r in saved.rows if r.lead_id != lead.lead_id] + [row])
        write_judge_file(saved, leads)  # after every call: a later failure must not lose a paid answer
        print(f"{row.score:>2}  {lead.lead_id}  ({row.model})  {row.reason}")
    print(f"spent ${spend.dollars:.4f}; {len(todo) - len(failed)} scored, {len(failed)} not; {judge_path()}")
    return 1 if failed else 0
