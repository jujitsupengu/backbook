"""Every record the pipeline writes. No record in this file holds a field about a person; the people stage keeps its own in people_records.py.

`SignalType` is generated from the labeller's signal list, config/taxonomy.md, so a type exists only if
he typed it. Each signal row of that file is a table row whose first two cells are the tier (1 or 2)
and the type's name; the third cell is the product it points at.
"""

from __future__ import annotations

import math
import re
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, NamedTuple

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from expansion_signals.paths import config_dir

TAXONOMY = config_dir() / "taxonomy.md"
MAX_SIGNAL_TYPES = 9  # the label page types a signal with the keys 1 to 9
WINDOW_DAYS = 180  # the plan's signal window


def read_signal_rows(path: Path = TAXONOMY) -> list[tuple[int, str, str]]:
    """(tier, type name as a lower_case word, product) for each signal row of the signal list."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
        if line.lstrip().startswith("|") and len(cells) >= 3 and cells[0] in ("1", "2"):
            name = re.sub(r"[^a-z0-9]+", "_", cells[1].lower()).strip("_")
            rows.append((int(cells[0]), name, cells[2]))
    names = [name for _, name, _ in rows]
    if not names or len(names) > MAX_SIGNAL_TYPES or len(set(names)) != len(names):
        raise ValueError(f"{path.name}: want 1 to {MAX_SIGNAL_TYPES} distinct signal rows, found {names}")
    return rows


_SIGNAL_ROWS = read_signal_rows()
SignalType = StrEnum("SignalType", {name: name for _, name, _ in _SIGNAL_ROWS})
SIGNAL_TIER: dict[SignalType, int] = {SignalType(name): tier for tier, name, _ in _SIGNAL_ROWS}
SIGNAL_PRODUCT: dict[SignalType, str] = {SignalType(name): product for _, name, product in _SIGNAL_ROWS}


class Route(NamedTuple):
    """One choice from the signal list's Products section: when the quote holds `word` (or always), the product and how its coverage row is found."""

    word: str | None
    kind: Literal["market", "method", "row"]
    key: str | None
    product: str


_ROUTE = re.compile(r"(?:if (?P<word>[\w-]+): )?(?P<kind>market|method|row (?P<key>[\w-]+)) -> (?P<product>.+)")


def _block(text: str, heading: str) -> list[str]:
    """The lines of the fenced block under `## heading`."""
    if f"## {heading}\n" not in text:
        raise ValueError(f"{TAXONOMY.name}: no {heading} section")
    section = text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    if section.count("```") < 2:
        raise ValueError(f"{TAXONOMY.name}: the {heading} section has no fenced block")
    return [line for line in section.split("```")[1].splitlines() if line.strip()]


def _per_type(lines: list[str], heading: str) -> dict[str, tuple[str, str]]:
    """{type: (marker, rest)} for lines `type [marker]: rest`; every type on the list exactly once."""
    found: dict[str, tuple[str, str]] = {}
    for line in lines:
        match = re.fullmatch(r"(\w+)(?: \[(\w+)\])?: (.+)", line.strip())
        if not match or match[1] not in SignalType.__members__ or match[1] in found:
            raise ValueError(f"{TAXONOMY.name}: {heading} line is not a new type on the list: {line!r}")
        found[match[1]] = (match[2] or "", match[3])
    if set(found) != set(SignalType.__members__):
        raise ValueError(f"{TAXONOMY.name}: {heading} must name every signal type; missing {sorted(set(SignalType.__members__) - set(found))}")
    return found


def _routes(text: str) -> list[Route]:
    routes = []
    for part in text.split(" ; "):
        match = _ROUTE.fullmatch(part.strip())
        if not match:
            raise ValueError(f"{TAXONOMY.name}: a Products choice is not `[if WORD: ](market | method | row KEY) -> Product`: {part!r}")
        routes.append(Route(match["word"], match["kind"].split()[0], match["key"], match["product"].strip()))
    return routes


_LIST_TEXT = TAXONOMY.read_text(encoding="utf-8")
_KEYWORD_LINES = _per_type(_block(_LIST_TEXT, "Keywords"), "Keywords")
SIGNAL_KEYWORDS: dict[SignalType, re.Pattern[str]] = {SignalType(name): re.compile(rest, re.IGNORECASE) for name, (_, rest) in _KEYWORD_LINES.items()}
JOB_TYPES: frozenset[SignalType] = frozenset(SignalType(name) for name, (marker, _) in _KEYWORD_LINES.items() if marker == "jobs")
SIGNAL_ROUTES: dict[SignalType, list[Route]] = {
    SignalType(name): _routes(rest) for name, (_, rest) in _per_type(_block(_LIST_TEXT, "Products"), "Products").items()
}

AM_TO_CONFIRM = "AM to confirm"
AmToConfirm = Literal["AM to confirm"]
Confidence = Literal["low", "medium", "high"]
Tier = Literal[1, 2]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
RobotsVerdict = Literal["allowed", "disallowed", "robots_unreadable", "not_checked"]
FIRST_TOUCH_MAX_WORDS = 120  # chosen: short enough to read at a glance, long enough for the signal, its date, the product and one question
_CURRENCY_CODE = r"(?:USD|EUR|GBP|AUD|CAD|NZD|JPY|HKD|SGD|AED|BRL|SEK|CHF|INR|MXN)"  # the markets the coverage table and the merchants name
_SCALE_WORD = r"(?:k|m|mn|b|bn|t|tn|trn|thousand|million|billion|trillion)"
_SCALE = rf"(?:[\s-]?{_SCALE_WORD})?"  # "20mn USD", "2.5-billion pounds"
_PLACE = r"(?:u\.?s\.?\s|(?-i:(?:[A-Z][\w.]*\s){0,2}))"  # "us", "U.S.", "Australian", "Hong Kong"; others capitalised, so "2026 payments in euros" is no figure
_MONEY_WORD = r"(?:dollars?|euros?|pounds?|cents?|pence)\b"
_PRICING_FIGURE = re.compile(  # a money amount, a percentage or a basis-point figure; an account manager quotes price, the draft never does
    rf"[$€£¥]\s?\d|\d{_SCALE}\s?(?-i:[A-Z]{{1,3}})?[$€£¥]|\b{_CURRENCY_CODE}\s?\d|\d{_SCALE}\s?{_CURRENCY_CODE}\b"
    rf"|\d{_SCALE}\s?{_PLACE}{_MONEY_WORD}|\d[\s-]?{_SCALE_WORD}\s+in\s+(?:{_CURRENCY_CODE}\b|{_PLACE}{_MONEY_WORD})"
    r"|\d\s?(?:%|percent\b|per cent\b|pct\b|percentage points?\b|bps?\b|basis[- ]points?\b)",  # "2026 BP" costs a rewrite, which beats sending a figure
    re.IGNORECASE,
)
FirstTouchCheck = Literal[
    "at_most_120_words",
    "no_person_name",
    "cites_signal_date",
    "no_pricing_figure",
    "sender_role_account_manager",
    "has_paragraph_breaks",
    "opens_on_the_problem",
]
RejectReasonType = Literal[
    "wrong_type",
    "stale_date",
    "right_quote_not_a_signal",
    "cross_reference_wrong",
    "first_touch_names_person_or_price",
    "already_known",
    "other",
]
VerdictAction = Literal["accept", "reject", "edit"]


def make_set_id(model: str, prompt_version: str) -> str:
    """Which five runs belong together: the model and the prompt they were run with."""
    return f"{model}@{prompt_version[:12]}"


def signal_identity(account_id: str, item_id: str, signal_type: str) -> str:
    """The one id for a signal across runs: a rephrased quote is the same signal, not a flip."""
    return f"{account_id}:{item_id}:{signal_type}"


def make_lead_id(signal_ids: list[str]) -> str:
    """A lead's id comes from its signals, so a redraft of the same signals has the same id and a verdict still finds it."""
    return "lead:" + "+".join(sorted(signal_ids))


def positive_cap(cap: float) -> bool:
    """A cap or price that can do its job: nan never compares as reached, so it would be no cap, and zero or less allows no call."""
    return math.isfinite(cap) and cap > 0


def too_long(body: str) -> str | None:
    words = len(body.split())
    return f"{words} words, at most {FIRST_TOUCH_MAX_WORDS}" if words > FIRST_TOUCH_MAX_WORDS else None


def pricing_figure(text: str) -> str | None:
    match = _PRICING_FIGURE.search(text)
    return f"a pricing figure: {match[0]!r}" if match else None


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProbeLink(Record):
    """What the probe learned about one page. Numbers only; never the page's text."""

    url: str
    robots: RobotsVerdict
    probed_at: AwareDatetime
    final_url: str | None = None
    status: int | None = None
    bytes: int | None = None
    visible_chars: int | None = None
    dated_items_180d: int | None = None
    error: str | None = None


class Account(Record):
    account_id: str
    name: str
    country: str
    is_us: bool
    customer_story: str = Field(description="Public page on which the payment provider names this merchant")
    links: list[ProbeLink]
    careers_feed: ProbeLink | None = None
    products_in_use: list[str] = []
    kept: bool
    strike_reason: str | None = None

    @model_validator(mode="after")
    def _struck_has_a_reason(self):
        if self.kept == bool(self.strike_reason):
            raise ValueError("a struck account needs a reason, and a kept account has none")
        return self


Slug = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(?:[_-][a-z0-9]+)*$")]
Domain = Annotated[str, StringConstraints(max_length=253, pattern=r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")]
MAX_CUSTOMERS = 100  # the ceiling a run may ask for; the default is in customers.py


class EvidenceQuote(Record):
    """A sentence found whole on a page that was read. Every field is required: a claim with no page behind it is not kept."""

    quote: str = Field(min_length=1, description="Word for word from the page's visible text (guard.verify_quote)")
    url: str
    read_at: AwareDatetime


class CompanyRef(Record):
    """The company the leads are for, as a person types it."""

    domain: Domain
    name: str | None = Field(default=None, description="Read from the company's own site when absent")


class NamedCustomer(Record):
    """A company the vendor's own public pages name as a customer. One with no whole quote is never written."""

    customer_id: Slug
    name: str = Field(min_length=1)
    domain: Domain | None = Field(default=None, description="The customer's own site, when the page links or names it; absence means not found, never none")
    evidence: EvidenceQuote
    products_named: list[str] = Field(default=[], description="Vendor products the evidence page names for this customer; empty means the page names none")
    source: Literal["public"] = "public"


class ProductLine(Record):
    """One thing the company sells, as its own pages say it."""

    name: str = Field(min_length=1)
    key: Slug = Field(description="The coverage row's key, and the signal list's `row KEY`")
    words: str = Field(min_length=1, description="What it does, in plain words, for a reader who has not met its name")
    evidence: EvidenceQuote


class ProposedSignal(Record):
    """One row of a signal list the model proposes from the profile. A person confirms the list before any stage reads it."""

    name: Slug
    tier: Tier
    counts_when: str = Field(min_length=1)
    keywords: str = Field(min_length=1, description="A regular expression; a paragraph enters the pool only if it matches")
    product: str = Field(description="The name of one ProductLine in the same profile")

    @model_validator(mode="after")
    def _keywords_compile(self):
        re.compile(self.keywords)
        return self


class CompanyProfile(Record):
    """What the company sells and the signals worth watching, read from its own pages. `confirmed` is set by a person, never by a stage."""

    company: CompanyRef
    what_it_is: str = Field(min_length=1, description='Completes "an account manager at ...", such as "a data platform company"')
    customer_team: str = Field(min_length=1, description="The team at a customer a first touch is addressed to")
    products: list[ProductLine] = Field(min_length=1)
    signals: list[ProposedSignal] = Field(min_length=1)
    confirmed: bool = False

    @model_validator(mode="after")
    def _signals_point_at_products(self):
        names = {product.name for product in self.products}
        if len(self.signals) > MAX_SIGNAL_TYPES:
            raise ValueError(f"at most {MAX_SIGNAL_TYPES} signal types: the label page types a signal with one key each")
        if len({s.name for s in self.signals}) != len(self.signals) or len({p.key for p in self.products}) != len(self.products):
            raise ValueError("signal names and product keys must each be distinct")
        if stray := [s.name for s in self.signals if s.product not in names]:
            raise ValueError(f"signals point at products the profile does not list: {stray}")
        return self


class Item(Record):
    """One numbered paragraph of a saved page, cut with no model involved."""

    account_id: str
    item_id: str
    source_url: str
    fetched_at: AwareDatetime
    date_hint: date
    text: str


class ExtractedSignal(Record):
    """What the model proposes; nothing here is trusted until the guard has passed the quote."""

    item_id: str
    signal_type: SignalType
    quote: str
    reason: str = Field(description="Why this is the signal, citing the paragraph number")
    confidence: Confidence


class Extraction(Record):
    """The model's answer for one merchant."""

    signals: list[ExtractedSignal]
    none_reason: str | None = Field(default=None, description="Why the merchant has no signal, when it has none")


class Signal(Record):
    """A signal whose whole quote is in its item. A failed quote is dropped and counted, never stored."""

    signal_id: str
    account_id: str
    run_id: str
    item_id: str
    signal_type: SignalType
    tier: Tier
    quote: str = Field(description="Word for word from the item: a saved page's paragraph, or for a job posting a sentence written from the careers feed")
    quote_verified: Literal[True]
    signal_date: date
    source_url: str
    reason: str
    confidence: Confidence = Field(description="The first run's answer; it can differ across a set's runs")
    runs_present: list[str] = Field(default=[], description="Filled in signals.json: the runs that proposed it")
    runs_finished: list[str] = Field(
        default=[], description="Filled in signals.json: the runs in which this merchant finished. Fewer present than finished is a flip"
    )

    @model_validator(mode="after")
    def _present_runs_finished(self):
        if not set(self.runs_present) <= set(self.runs_finished):
            raise ValueError("a signal cannot be present in a run in which its merchant did not finish")
        return self


class TokenUsage(Record):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class AccountRun(Record):
    """One merchant in one run, in exactly one of four states: signals, none_reason, no_data or model_error.

    no_data means its fetch failed. model_error means the call failed, was refused, was cut off or answered
    outside the shape, or that no call was made because the spend cap was reached or the run had stopped.
    """

    account_id: str
    signals: list[Signal] = []
    none_reason: str | None = Field(default=None, min_length=1)
    no_data: bool = False
    model_error: str | None = Field(default=None, min_length=1)
    dropped: int = Field(default=0, ge=0, description="Signals the guard removed: item not in the pool, date outside the window, or quote not in the item")
    usage: TokenUsage | None = Field(default=None, description="This merchant's one call; none when no call was made")

    @model_validator(mode="after")
    def _exactly_one_state(self):
        states = [bool(self.signals), self.none_reason is not None, self.no_data, self.model_error is not None]
        if sum(states) != 1:
            raise ValueError("a merchant is in exactly one state: signals, none_reason, no_data or model_error")
        return self


class ExtractionRun(Record):
    run_id: str
    started_at: AwareDatetime
    model: str = Field(description="The model the service reported on its answer, so a change across runs shows")
    prompt_version: Sha256 = Field(description="sha256 of the prompt text, computed")
    set_id: str = Field(description="make_set_id(model, prompt_version): the runs that count together")
    code_commit: str
    knobs: dict[str, int | float | str] = Field(description="Every named constant the run read, with its value")
    labels_sha256: Sha256 = Field(description="sha256 of the committed labels.json this run was made after; of nothing for an unlabelled run")
    labelled: bool = Field(default=True, description="False for a run made with --unlabelled: a company nobody has labelled, so no count can score it")
    complete: bool = Field(description="False when any merchant ended in model_error")
    accounts: list[AccountRun]

    @model_validator(mode="after")
    def _derived_fields_agree(self):
        if self.set_id != make_set_id(self.model, self.prompt_version):
            raise ValueError("set_id is the model plus the prompt version")
        if self.complete != all(account.model_error is None for account in self.accounts):
            raise ValueError("complete is false exactly when a merchant has a model_error")
        return self


class SignalSet(Record):
    """data/signals.json: the union of one set's runs, written only by ensemble.py."""

    set_id: str
    run_ids: list[str]
    complete: bool
    signals: list[Signal]


class CrossReference(Record):
    signal_id: str
    account_id: str
    result: Literal["pass", "fail", "unknown"]
    product: str
    covered: bool | None = None
    in_use: bool | None = None
    coverage_url: str | None = None
    coverage_fetched_at: AwareDatetime | None = None
    reason: str

    @model_validator(mode="after")
    def _pass_needs_a_dated_row(self):
        if self.result == "pass" and not (
            self.coverage_url and self.coverage_fetched_at and self.covered is True and self.in_use is False
        ):
            raise ValueError("a pass must come from a dated coverage row, covered and not in use")
        return self


class MEDDPICC(Record):
    """The sales qualification checklist. Four fields from public facts, four the account manager confirms."""

    metrics: str
    decision_criteria: str
    identified_pain: str
    competition: str
    economic_buyer: AmToConfirm = AM_TO_CONFIRM
    decision_process: AmToConfirm = AM_TO_CONFIRM
    paper_process: AmToConfirm = AM_TO_CONFIRM
    champion: AmToConfirm = AM_TO_CONFIRM


class FirstTouch(Record):
    """The first message. The account manager sends it; the tool only drafts it."""

    subject: str
    body: str
    sender_role: Literal["account manager"] = "account manager"
    checks_passed: list[FirstTouchCheck] = Field(min_length=1)

    @model_validator(mode="after")
    def _body_holds(self):
        if problem := too_long(self.body) or pricing_figure(self.body):
            raise ValueError(problem)
        return self


class LeadDraft(Record):
    """What the model writes for a lead; code sets every id, rank and date on the Lead."""

    why_now: str
    what_to_check_internally: str
    meddpicc: MEDDPICC
    subject: str
    body: str


class Lead(Record):
    """Cannot be created unless the quote was verified and the cross-reference passed."""

    lead_id: str
    account_id: str
    owner_region: str = Field(description="The account team that owns this merchant; a team, never a person")
    run_id: str
    signal_ids: list[str] = Field(min_length=1)
    signal_type: SignalType
    tier: Tier
    product: str
    quote: str = Field(description="Word for word from the item: a saved page's paragraph, or for a job posting a sentence written from the careers feed")
    quote_verified: Literal[True]
    source_url: str
    signal_date: date
    days_since_signal: int = Field(ge=0)
    xref_result: Literal["pass"]
    account_score: int = Field(ge=0)
    rank: int = Field(ge=1)
    confidence: Confidence = Field(description="The first run's answer; it can differ across a set's runs")
    why_now: str
    what_to_check_internally: str
    meddpicc: MEDDPICC
    first_touch: FirstTouch

    @model_validator(mode="after")
    def _id_comes_from_the_signals(self):
        if self.lead_id != make_lead_id(self.signal_ids):
            raise ValueError("lead_id is derived from the sorted signal_ids")
        return self


class SalesforceRecord(Record):
    """The fields an opportunity would hold. Written only when the account manager accepts a lead."""

    account_id: str
    lead_id: str
    opportunity_name: str
    opportunity_type: Literal["expansion"] = "expansion"
    stage: Literal["signal"] = "signal"
    source: str
    product: str
    evidence_url: str
    signal_quote: str
    next_step: str
    due_date: date
    owner_role: Literal["account manager"] = "account manager"
    value_basis: str = Field(description="Extra routed volume times the merchant's net take rate; payment volume is never revenue")
    created_at: AwareDatetime
    meddpicc: MEDDPICC


class FirstTouchEdit(Record):
    draft_text: str
    sent_text: str
    sent_subject: str | None = Field(default=None, description="Set when the subject changed; absent means the draft's subject went")


class Verdict(Record):
    """The account manager's decision on one lead. One row per lead, replaced on a new verdict."""

    lead_id: str
    account_id: str
    signal_ids: list[str] = Field(min_length=1, description="Ties the verdict to the signals when the lead is redrafted")
    draft_sha256: Sha256 = Field(description="eval.draft_sha256 of the lead this verdict judged")
    action: VerdictAction
    decided_at: AwareDatetime
    seconds_to_verdict: float = Field(ge=0)
    record: SalesforceRecord | None = None
    reviewer_note: str | None = None
    reason: str | None = None
    reject_reason_type: RejectReasonType | None = None
    revisit_date: date | None = None
    edit: FirstTouchEdit | None = None

    @model_validator(mode="after")
    def _action_has_its_evidence(self):
        if self.lead_id != make_lead_id(self.signal_ids):
            raise ValueError("lead_id is derived from the sorted signal_ids")
        if self.action == "accept" and not self.record:
            raise ValueError("an accept fills the record")
        if self.action != "accept" and self.record:
            raise ValueError("a record is written only on accept")
        if self.action == "reject" and not (self.reason and self.reject_reason_type):
            raise ValueError("a reject carries a reason and its type")
        if self.action == "edit" and not self.edit:
            raise ValueError("an edit carries what changed")
        return self


class SetAside(Record):
    """A lead set aside on reading its draft, before the list opens. Not a verdict: no account manager decided it and no time was measured, so eval does not count it."""

    lead_id: str
    reject_reason_type: RejectReasonType
    reason: str = Field(min_length=1)


class Label(Record):
    """the labeller's blind judgment of one item, written before any model run."""

    account_id: str
    item_id: str
    signal_type: SignalType | None = Field(description="None means the item holds no signal")
    decision: Literal["take", "decline", "unsure"]
    labelled_at: AwareDatetime


Pending = Literal["pending"]


class TypeCounts(Record):
    signal_type: SignalType
    tier: Tier
    flagged: int = Field(ge=0)
    real: int = Field(ge=0)
    labelled: int = Field(ge=0)
    found: int = Field(ge=0)


class EvalCounts(Record):
    """The whole numbers on slide six. Pending until the verdicts exist."""

    merchants_shortlisted: int
    merchants_read: int
    items: int
    per_type: list[TypeCounts]
    dropped: int
    unsupported_shown: int
    flips_tier_one: int
    flips_tier_two: int
    unsure_labels: int
    funnel: dict[str, int]
    cross_reference_right: int | Pending = "pending"
    cross_reference_checked: int | Pending = "pending"
    leads_accepted: int | Pending = "pending"
    leads_rejected: int | Pending = "pending"
    leads_edited: int | Pending = "pending"
    first_touch_unchanged: int | Pending = "pending"
    first_touch_edited: int | Pending = "pending"
    first_touch_discarded: int | Pending = "pending"
    median_seconds_to_verdict: float | Pending = "pending"
    problem_groups: dict[str, int] = {}


class JudgeRow(Record):
    lead_id: str
    model: str
    score: int = Field(ge=1, le=10)
    reason: str
    verdict: VerdictAction | Pending = "pending"
    agrees: bool | Pending = "pending"


class EvalReport(Record):
    generated_at: AwareDatetime
    status: Literal["directional"] = "directional"
    counts: EvalCounts
    before_fix: EvalCounts | None = Field(default=None, description="The counts before the labeller's one prompt fix")
    judge: list[JudgeRow] = []
    judge_agreement: str | Pending = "pending"
