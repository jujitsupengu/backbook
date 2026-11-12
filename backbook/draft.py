"""Draft a lead and a first touch for every signal that passed the cross-reference.

  backbook draft --max-usd CAP [--model M]   up to two calls per lead, writes data/leads.json
  backbook draft --dry-run                   says what would be drafted; no call
  backbook draft --new-only --max-usd CAP    drafts only signals with no lead yet; every existing lead stays as written

The model drafts and never sends. Code sets every id, rank and date, and runs the five first-touch
checks; a draft that fails one is written again once with the failure named, then counted and left out.
A lead that cannot be redrafted keeps its earlier draft while that draft still fits its signal: a failed
run must not destroy a paid answer. An error every lead would hit stops further calls, and what was paid
for is still written. A run whose every lead failed never replaces a file that holds some. A lead with a
verdict keeps its draft and is not redrafted, so the verdict still describes the words the reviewer saw; if
that draft no longer fits, the lead is left out until the verdict is removed. A rejected lead stays in the
file, with its reason on the page, while its signal still passes.
Key: read from ANTHROPIC_API_KEY by the SDK, never printed or written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import date
from pathlib import Path
from typing import NamedTuple

import anthropic
from pydantic import TypeAdapter

from backbook.ensemble import DEFAULT_MODEL, read_set
from backbook.extract import MAX_RETRIES, PRICE_PER_MTOK, Spend
from backbook.paths import data_dir
from backbook.schemas import (
    FIRST_TOUCH_MAX_WORDS,
    WINDOW_DAYS,
    Account,
    CrossReference,
    FirstTouch,
    Lead,
    LeadDraft,
    MEDDPICC,
    Signal,
    TokenUsage,
    Verdict,
    make_lead_id,
    positive_cap,
    pricing_figure,
    too_long,
)
from backbook.xref import PRODUCTS_WITH_A_ROW, CoverageRow, account_score, cross_reference, crossrefs_path, find_row, load_coverage, read_accounts, read_signals

MAX_TOKENS = 8000  # thinking counts against this: a lead with thin facts used all of 4000 twice, and its answer is about 400 words
EFFORT = "high"  # as in the extractor: Sonnet 5.5's default, written down so it is sent the same to any model
MAX_ATTEMPTS = 2  # one rewrite, told what failed; a second failure is a lead left out and counted, not a loop that spends
DRAFT_WORD_TARGET = FIRST_TOUCH_MAX_WORDS - 20  # the model counts words loosely, so it is asked for fewer than the limit
SIGN_OFF = "Your Acme Pay account manager"

_CAPITALISED_PAIR = r"[A-Z][\w’'-]+\s+[A-Z][\w’'-]+"
_NAME_THEN_TITLE = re.compile(rf"\b({_CAPITALISED_PAIR}),?\s+(?:CEO|Chief|Founder|President|Head)\b")
_SAID_THEN_NAME = re.compile(rf"\bsaid\s+({_CAPITALISED_PAIR})")
_ANOTHER_PAIR = re.compile(_CAPITALISED_PAIR)
_NAME_REACH = 60  # characters past the title: "Head of U.S. Payments, Corie Barry" is 34. Not a sentence, since "Dr." and a wrapped line do not end one

TEMPLATES = {  # one per product: what the three paragraphs say, in order. The "rather than" clause is what makes the outcome a benefit; keep it
    "Local acquiring": "Problem: card payments from buyers in that country to get approved there. Say we hold a local acquiring licence in that country, in plain words. Outcome: its card payments in that country acquired under a licence in that country, rather than from outside it. Say it sits beside what it already runs with us. Ask whether a walk-through of a local setup would be useful.",
    "Processing in that jurisdiction": "Problem: payments to take there under the new licence. Say what we offer for processing in that place, in plain words. Outcome: its payments there processed in that place under our licence, rather than routed from elsewhere. Say it sits beside what it already runs with us. Ask whether a conversation about the setup there would be useful.",
    "A second provider for that region": "Problem: payments in that region that depend on one provider. Do not criticise the provider named. Say what we offer in that market, in plain words. Outcome: a second route for that region's payments, rather than depending on one provider. Say it sits beside what it already runs with us. Ask whether a conversation about a second provider there would be useful.",
    "Alternative payment methods": "Problem: customers who want to pay that way to take at checkout. Say we support that method, in plain words. Outcome: customers paying that way accepted on the integration it already has with us, rather than a new integration for that method. Say it runs on that integration. Ask whether it would help to run it there.",
    "Agentic commerce support": "Problem: orders that begin outside its own checkout and still have to be paid. Say what we have adopted for agentic commerce, in plain words. Outcome: orders an agent places paid through what it already runs with us, rather than a payments setup built only for that channel. Say it sits beside what it already runs with us. Ask whether a conversation about how those orders are paid would be useful.",
    "Smart Approvals": "Problem: more of its payments to get approved, at lower cost. Say what Smart Approvals does, in plain words. Outcome: more of the payments it already takes approved, at lower processing cost, without its team building that optimisation itself. Say it sits beside what it already runs with us. Ask whether a conversation about it would be useful.",
    "Fraud Shield": "Problem: which payments to let through and which to stop. Say what Fraud Shield does, in plain words. Outcome: genuine payments let through and bad ones stopped as part of the setup it already runs with us, rather than a separate fraud tool for its team to run. Say it sits beside what it already runs with us. Ask whether a conversation about it would be useful.",
    "Payouts": "Problem: more sellers to pay, in more countries. Say what Payouts does, in plain words. Outcome: sellers paid through one integration as more countries come on, rather than a payout setup per country. Say it sits beside what it already runs with us. Ask whether a conversation about it would be useful.",
}

if set(TEMPLATES) != PRODUCTS_WITH_A_ROW:  # found here, not as a KeyError part-way through a paid run
    raise RuntimeError("every product the cross-reference can pass needs a first-touch template")

SYSTEM = f"""You draft one expansion lead for an account manager at Acme Pay, a payments company. The merchant already uses Acme Pay. A person reads your draft, decides whether to send it, and may change it. You never send anything.

Use only the facts you are given: the merchant's own sentence and its date, the product, the sentence from Acme Pay's public page, and what the merchant's public customer story lists. Add nothing you know from elsewhere. Invent no figure, no customer result and no claim about the product beyond that page sentence.

Fields:
- why_now: one or two sentences saying what the merchant announced, when, and why that opens a conversation about this product.
- what_to_check_internally: one or two sentences saying what the account manager should check in the company's own records before sending. The check so far read public pages only, so say what they cannot show.
- meddpicc.metrics: the measure this product would move for this merchant, in words, with no number.
- meddpicc.decision_criteria: what the merchant is likely to weigh, as far as its sentence shows; "Not public" when it shows nothing.
- meddpicc.identified_pain: the need its sentence shows; "Not public" when it shows none.
- meddpicc.competition: a rival provider its sentence names; otherwise "None named publicly".
- meddpicc's other four fields are always exactly "AM to confirm". Do not use those words anywhere else.
- subject: under ten words.
- body: the first message, as below.

The body:
- at most {DRAFT_WORD_TARGET} words, from the merchant's account manager to its payments team, written as that account manager speaking for Acme Pay: say "we" and "our", never "Acme Pay's public page says" or "our page says". You are not quoting a website; you work there.
- is laid out as lines: "Hello," alone on the first line, then a blank line, then three paragraphs with one blank line between each, then a blank line, then "{SIGN_OFF}" alone on the last line. Each paragraph is one or two sentences.
- paragraph one, the problem and why: one sentence only, a question, in this shape: "Do you have <the problem the template names, in this merchant's terms>, because <merchant> announced on <date> that <what it announced>?". Give the date written exactly as you are told to write it. That date is the date on the merchant's page, which is when it said so and not when the thing happened: write "announced on" or "dated", and never say something launched or happened on that date. A job posting is what the merchant published, not what it suggests: write "because your job posting dated <date> is for <the role>".
- paragraph two, how we help and what you get: names the product and says in plain words what it does, using only what the page sentence says. Then one sentence beginning "For you, that means" that gives the Outcome the template names: what the merchant gets, then "rather than" or "without" and what it would otherwise have to build, run or depend on. "Handled", "supported" or the product's name on its own is not an outcome. Reason only from the announcement, the page sentence and what the merchant's public customer story lists; no speed, coverage, volume or result the page sentence does not state, and no promise.
- paragraph three, why Acme Pay, then the question: one sentence saying the product sits beside what the merchant already runs with us, naming what the merchant's public customer story lists, so it is an addition to the setup it already has rather than a new provider. Then one question asking whether a conversation would be useful rather than who owns something. That question is the last line before the sign-off.
- follows the template you are given.
- names no person, in any field. Refer to roles only.
- holds no price, fee, percentage or other figure about cost or performance."""

USER = """Merchant: {merchant}
Its sentence, public and dated: "{quote}"
Write the date exactly as: {written_date}
Product to raise: {product}
Acme Pay's public page says: "{page_sentence}"
The merchant's public customer story lists as in use: {in_use}
Template for the body: {template}"""


class Planned(NamedTuple):
    """One signal that passed, with everything code decides about its lead before the model is called."""

    signal: Signal
    xref: CrossReference
    account: Account
    row: CoverageRow
    score: int
    days_since_signal: int


def prompt_version() -> str:
    text = "\n".join([SYSTEM, USER, json.dumps(TEMPLATES, sort_keys=True), json.dumps(LeadDraft.model_json_schema(), sort_keys=True)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def written_date(day: date) -> str:
    return f"{day.day} {day:%B %Y}"


def owner_region(account: Account) -> str:
    """The team, never a person. An assumption from outside: the tool knows only US or not, so a non-US merchant names no region."""
    return "North America account team" if account.is_us else "the merchant's account team"


def person_name_in(body: str) -> str | None:
    """The guard's written predicate: a capitalised pair followed by a title, or "said" followed by a capitalised pair.

    A pair that is exactly a merchant's name is the company, as in "Northwind Retail Head of Payments", unless another capitalised
    pair comes in the next 60 characters, as in "Northwind Retail CEO, Corie Barry". "Tailspin Rides Eats Chief Product Officer" is refused: a false
    refusal costs one more call, and a false pass sends a person's name. A name in any other shape passes it, which the README says.
    """
    merchants = {account.name for account in read_accounts().values()}
    for pattern in (_NAME_THEN_TITLE, _SAID_THEN_NAME):
        for match in pattern.finditer(body):
            if match[1] not in merchants or _ANOTHER_PAIR.search(body, match.end(), match.end() + _NAME_REACH):
                return match[0]
    return None


def _wrong_date(body: str, day: date) -> str | None:
    """The whole date, so "11 July 2026" does not pass for "1 July 2026"."""
    if re.search(rf"(?<!\d){re.escape(written_date(day))}", body):
        return None
    return f"it does not give the date written exactly as {written_date(day)}"


def _named_person(text: str) -> str | None:
    name = person_name_in(text)
    return f"it names a person: {name!r}" if name else None


def _opening_question(body: str) -> str | None:
    """The first paragraph is the one the merchant reads: its problem and why, as one question."""
    paragraphs = [p.strip() for p in body.replace("\r\n", "\n").split("\n\n") if p.strip()]
    first = paragraphs[1] if len(paragraphs) > 1 else ""
    if not first.startswith("Do you have ") or " because " not in first:
        return 'its first paragraph is not "Do you have X, because Y?"'
    if not first.endswith("?") or re.search(r"[.!?]\s", first):
        return "its first paragraph is not one sentence ending on a question"
    return None


def _paragraph_breaks(body: str) -> str | None:
    """The layout the page and the merchant's mail client show: the greeting and sign-off alone, three or four paragraphs between, ending on the question."""
    lines = [line.rstrip() for line in body.replace("\r\n", "\n").strip().split("\n")]
    if lines[0] != "Hello,":
        return 'its first line is not "Hello," alone'
    if lines[-1] != SIGN_OFF:
        return f'its last line is not "{SIGN_OFF}" alone'
    if len(lines) < 3 or lines[1] or lines[-2]:
        return "it has no blank line after the greeting or before the sign-off"
    middle = "\n".join(lines[2:-2])
    if "\n\n\n" in middle:
        return "it has more than one blank line in a row"
    paragraphs = [p for p in middle.split("\n\n") if p.strip()]
    if not 3 <= len(paragraphs) <= 4:
        return f"it has {len(paragraphs)} paragraphs between the greeting and the sign-off, not three or four"
    return None if paragraphs[-1].endswith("?") else "the last paragraph does not end on a question"


CHECKS = {  # each check that FirstTouch.checks_passed can name, and what fails it: (body, the other words the model wrote, signal date)
    "at_most_120_words": lambda body, rest, day: too_long(body),
    "no_pricing_figure": lambda body, rest, day: pricing_figure(f"{body}\n{rest}"),
    "no_person_name": lambda body, rest, day: _named_person(f"{body}\n{rest}"),
    "cites_signal_date": lambda body, rest, day: _wrong_date(body, day),
    "sender_role_account_manager": lambda body, rest, day: None if body.rstrip().endswith(SIGN_OFF) else f'it does not end "{SIGN_OFF}"',
    "has_paragraph_breaks": lambda body, rest, day: _paragraph_breaks(body),
    "opens_on_the_problem": lambda body, rest, day: _opening_question(body),
}


def check_failures(body: str, rest: str, signal_date: date) -> list[str]:
    """Why a draft cannot stand, one line each. An empty list is what lets a lead list every check as passed."""
    return [why for check in CHECKS.values() if (why := check(body, rest, signal_date))]


def other_words(subject: str, why_now: str, what_to_check: str, meddpicc: MEDDPICC) -> str:
    """Everything else the model wrote: the subject is sent, and the rest is read by the account manager."""
    return "\n".join([subject, why_now, what_to_check, meddpicc.metrics, meddpicc.decision_criteria, meddpicc.identified_pain, meddpicc.competition])


def verdict_actions() -> dict[str, str]:
    """What the review page decided on each lead, by id. No file means nothing decided."""
    path = data_dir() / "verdicts.json"
    if not path.exists():
        return {}
    return {v.lead_id: v.action for v in TypeAdapter(list[Verdict]).validate_json(path.read_bytes())}


def plan_leads() -> tuple[list[Planned], list[str]]:
    """Signals that passed and were not rejected, best first: score, then tier, so one tier-one outranks three tier-two at equal scores.

    Also the ids of the leads rejected while their signal still passes, the only ones leads.json keeps for that reason.
    """
    signal_set = read_signals()
    run_days = {run.run_id: run.started_at.date() for run in read_set(signal_set.set_id)}
    signals = {signal.signal_id: signal for signal in signal_set.signals}
    xrefs = {x.signal_id: x for x in TypeAdapter(list[CrossReference]).validate_json(crossrefs_path().read_bytes())}
    if missing := sorted(set(signals) ^ set(xrefs)):
        raise ValueError(f"signals.json and crossrefs.json disagree on {missing}: run backbook xref --signals")
    accounts, rows, actions = read_accounts(), load_coverage(data_dir() / "coverage.json"), verdict_actions()
    planned, rejected = [], []
    for signal_id, xref in xrefs.items():
        signal = signals[signal_id]
        if cross_reference(signal, accounts[signal.account_id], rows) != xref:  # the coverage table or the account changed since it was written
            raise ValueError(f"crossrefs.json is stale for {signal_id}: run backbook xref --signals")
        if xref.result != "pass":
            continue
        if actions.get(make_lead_id([signal_id])) == "reject":
            rejected.append(make_lead_id([signal_id]))
            continue
        as_of = run_days[signal.run_id]  # a redraft next week gives the same number
        if (as_of - signal.signal_date).days > WINDOW_DAYS and make_lead_id([signal_id]) not in actions:  # the guard counts from the read of the page, so a pool used long after can get here
            print(f"no lead for {signal_id}: {(as_of - signal.signal_date).days} days old when its run started, past the {WINDOW_DAYS}-day window", file=sys.stderr)
            continue
        own = [s for s in signal_set.signals if s.account_id == signal.account_id]
        _, row = find_row(signal, rows)
        planned.append(Planned(signal, xref, accounts[signal.account_id], row, account_score(own, as_of), (as_of - signal.signal_date).days))
    planned.sort(key=lambda p: (-p.score, p.signal.tier, p.days_since_signal, p.signal.signal_id))
    return planned, rejected


def call_model(client, model: str, user: str, system: str = SYSTEM) -> tuple[LeadDraft | None, str | None, TokenUsage | None]:
    """One call. As in the extractor, the answer is parsed after stop_reason is read, so a refused or cut-off answer is still counted."""
    try:
        response = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": anthropic.transform_schema(LeadDraft)}},
        )
    except (anthropic.AuthenticationError, anthropic.BadRequestError, anthropic.PermissionDeniedError, anthropic.NotFoundError):
        raise  # every lead would fail the same way, a used-up spending limit among them: stop the run
    except anthropic.APIError as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:200]}", None
    usage = TokenUsage(input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens)
    if response.stop_reason == "refusal":
        return None, "refused", usage
    if response.stop_reason == "max_tokens":
        return None, f"cut off at max_tokens {MAX_TOKENS}", usage
    text = next((block.text for block in response.content if block.type == "text"), "")
    try:
        return LeadDraft.model_validate_json(text), None, usage
    except ValueError as exc:
        return None, f"answer did not fit the shape: {str(exc)[:200]}", usage


def facts(plan: Planned, user: str = USER) -> str:
    return user.format(
        merchant=plan.account.name,
        quote=plan.signal.quote,
        written_date=written_date(plan.signal.signal_date),
        product=plan.xref.product,
        page_sentence=plan.row.quote,
        in_use=", ".join(plan.account.products_in_use) or "nothing named",
        template=TEMPLATES[plan.xref.product],
    )


def make_lead(plan: Planned, draft: LeadDraft, rank: int) -> Lead:
    """Everything but the draft's words comes from code. Reached only after check_failures came back empty."""
    signal = plan.signal
    return Lead(
        lead_id=make_lead_id([signal.signal_id]),
        account_id=signal.account_id,
        owner_region=owner_region(plan.account),
        run_id=signal.run_id,
        signal_ids=[signal.signal_id],
        signal_type=signal.signal_type,
        tier=signal.tier,
        product=plan.xref.product,
        quote=signal.quote,
        quote_verified=signal.quote_verified,
        source_url=signal.source_url,
        signal_date=signal.signal_date,
        days_since_signal=plan.days_since_signal,
        xref_result=plan.xref.result,
        account_score=plan.score,
        rank=rank,
        confidence=signal.confidence,
        why_now=draft.why_now,
        what_to_check_internally=draft.what_to_check_internally,
        meddpicc=draft.meddpicc,
        first_touch=FirstTouch(subject=draft.subject, body=draft.body, checks_passed=list(CHECKS)),
    )


def draft_lead(plan: Planned, rank: int, client, model: str, spend: Spend, system: str = SYSTEM, user_template: str = USER) -> Lead | str:
    """A lead, or why there is none."""
    user, why = facts(plan, user_template), ""
    for _ in range(MAX_ATTEMPTS):
        if spend.exhausted():
            return f"spend cap ${spend.cap:.2f} reached before this call"
        draft, error, usage = call_model(client, model, user, system)
        if usage:
            spend.add(usage)
        if error:
            return error
        failures = check_failures(draft.body, other_words(draft.subject, draft.why_now, draft.what_to_check_internally, draft.meddpicc), plan.signal.signal_date)
        if not failures:
            return make_lead(plan, draft, rank)
        why = "; ".join(failures)
        user = f"{facts(plan, user_template)}\n\nA previous draft failed these checks, so write it again: {why}"
    return f"failed its checks after {MAX_ATTEMPTS} attempts: {why}"


def leads_path() -> Path:
    return data_dir() / "leads.json"


def read_leads() -> dict[str, Lead]:
    """The leads already written, by id. No file means none."""
    if not leads_path().exists():
        return {}
    return {lead.lead_id: lead for lead in TypeAdapter(list[Lead]).validate_json(leads_path().read_bytes())}


def still_fits(lead: Lead, plan: Planned) -> bool:
    """An earlier draft stands in only if it is about the same quote, date and product, and passes the checks as they are now."""
    rest = other_words(lead.first_touch.subject, lead.why_now, lead.what_to_check_internally, lead.meddpicc)
    same = (lead.quote, lead.signal_date, lead.product) == (plan.signal.quote, plan.signal.signal_date, plan.xref.product)
    return same and not check_failures(lead.first_touch.body, rest, plan.signal.signal_date)


def write_leads(leads: list[Lead]) -> None:
    """One field per line, so `grep -c "AM to confirm"` counts four per lead."""
    body = [lead.model_dump(mode="json") for lead in leads]
    leads_path().write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="backbook draft")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--new-only", action="store_true")
    return parser.parse_args(args)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        planned, rejected = plan_leads()
        earlier = read_leads()
    except (OSError, ValueError) as exc:
        print(f"draft refused, no model was called: {exc}", file=sys.stderr)
        return 1
    held = set(earlier) if args.new_only else set()  # with --new-only a lead that exists stays as written; the plan still decides whether it stays and where it ranks
    actions = verdict_actions()
    print(f"model {args.model}; {len(planned)} leads planned, {len(rejected)} skipped as rejected; prompt_version {prompt_version()[:12]}")
    for plan in planned:
        lead_id = make_lead_id([plan.signal.signal_id])
        fits = lead_id in earlier and still_fits(earlier[lead_id], plan)
        note = f" (has a verdict, {actions[lead_id]}: {'keeps its draft' if fits else 'left out, its draft no longer fits'})" if lead_id in actions else ""
        print(f"  score {plan.score} tier {plan.signal.tier} {plan.days_since_signal:>3} days {plan.signal.signal_id} -> {plan.xref.product}{note}")
    if args.dry_run:
        return 0
    if args.model not in PRICE_PER_MTOK or args.max_usd is None or not positive_cap(args.max_usd):
        print(f"a paid run needs a positive --max-usd CAP and a model in {sorted(PRICE_PER_MTOK)}", file=sys.stderr)
        return 2
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set for this command", file=sys.stderr)
        return 2

    spend, client = Spend(args.model, args.max_usd), anthropic.Anthropic(max_retries=MAX_RETRIES)
    leads, not_redrafted, drafted, stopped = [], [], 0, None
    for plan in planned:
        rank = len(leads) + 1
        lead_id = make_lead_id([plan.signal.signal_id])
        before = earlier.get(lead_id)
        if lead_id in held:
            leads.append(before.model_copy(update={"rank": rank, "account_score": plan.score, "days_since_signal": plan.days_since_signal}))
            continue
        kept = before if before and still_fits(before, plan) else None
        if lead_id in actions and not kept:  # new words would carry a verdict nobody gave them
            way_back = "its signal is past the window, so it cannot be drafted again" if plan.days_since_signal > WINDOW_DAYS else "remove that verdict to draft it again"
            not_redrafted.append(f"left out {plan.signal.signal_id}: its {actions[lead_id]} verdict judged a draft that no longer fits; {way_back}")
            continue
        if lead_id in actions:
            leads.append(kept.model_copy(update={"rank": rank, "account_score": plan.score, "days_since_signal": plan.days_since_signal}))
            continue
        try:
            result = stopped or draft_lead(plan, rank, client, args.model, spend)
        except anthropic.APIStatusError as exc:
            result = stopped = f"run stopped: {exc.message[:300]}"
        if isinstance(result, Lead):
            leads.append(result)
            drafted += 1
            continue
        not_redrafted.append(f"{'kept the earlier draft of' if kept else 'left out'} {plan.signal.signal_id}: {result}")
        if kept:
            leads.append(kept.model_copy(update={"rank": rank, "account_score": plan.score, "days_since_signal": plan.days_since_signal}))
    if stopped and not drafted:
        print(f"{leads_path().name} not changed, no new draft to write; spent ${spend.dollars:.3f}: {stopped}", file=sys.stderr)
        return 1
    if earlier and planned and not leads:
        print(f"{leads_path().name} not changed: this run has no lead to replace its {len(earlier)}; spent ${spend.dollars:.3f}", file=sys.stderr)
        for line in not_redrafted:
            print(f"  {line}", file=sys.stderr)
        return 1
    listed = {lead.lead_id for lead in leads}
    for lead_id in rejected:  # not planned, and stays so the page can show it with its reason
        if lead_id in earlier and lead_id not in listed:
            leads.append(earlier[lead_id].model_copy(update={"rank": len(leads) + 1}))
    write_leads(leads)
    print(f"wrote {leads_path().name}: {len(leads)} leads, {drafted} newly drafted, {len(not_redrafted)} not redrafted; spent ${spend.dollars:.3f}")
    for line in not_redrafted:
        print(f"  {line}", file=sys.stderr)
    if not leads:
        print("0 leads: the review page has nothing to show", file=sys.stderr)
    return 1 if not_redrafted or not leads else 0
