"""The coverage table: what the company's own public pages say it sells, each row with its quote.

  backbook xref              builds data/coverage.json from the cache, no network
  backbook xref --selfcheck  re-checks every row's quote on its saved page; one failure exits 1
  backbook xref --signals    cross-references every signal in signals.json, writes data/crossrefs.json

The company says "57 domestic processing countries" and does not name them, so a country-level
acquiring row exists only where a dated newsroom item names the country. A country missing from
the table is unknown, never covered.

Code decides here, not the model: pass when a dated row covers what the signal points at and the
merchant's public customer story does not list it; fail when the story lists it; unknown otherwise.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, TypeAdapter, model_validator

from backbook.ensemble import DEFAULT_MODEL, read_set, signals_path, union
from backbook.fetch import DATA, Page, cached_coverage
from backbook.guard import verify_quote
from backbook.paths import data_dir
from backbook.probe import WINDOW_DAYS, _dates_in
from backbook.schemas import SIGNAL_PRODUCT, Account, CrossReference, Record, Signal, SignalSet, SignalType

COVERAGE = DATA / "coverage.json"
MIN_ROWS = 60  # the company's pages list over 50 countries and dozens of methods; fewer means the loader misread them
MAX_AGE_DAYS = 31  # coverage pages are re-read monthly, so an older row has missed a read
MIN_QUOTE_CHARS = 40  # shorter is a heading, which says nothing about what is sold
GLOBAL_COUNTRY_COUNT = 30  # a method consumers can use in this many countries is not a regional one

_METHOD = re.compile(r"/payment-methods/([^/]+)$")
_PRODUCT = re.compile(r"/(?:products|solutions|technology)/([^/]+)$")
_COVERAGE_PAGE = "/solutions/global-coverage"
_NEWS = "/newsroom/"
_NEWS_PRODUCTS = {"vendor-adopts-acp": "agentic_commerce"}  # a product with no page of its own, only its announcement
_GLOBAL_COUNT = re.compile(r"^(?:Over )?\d+ (processing currencies|domestic processing countries|settlement currencies)$")
_REGIONS_LINE = re.compile(r"^Licensed acquiring in APAC, MEA, UK and EEA")
_REGIONS = ("apac", "menap", "uk_and_eea")  # the US on that line is a country, so it needs a newsroom item below
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_ALIASES = {  # "America" is left out: it would also match "North America", which is a region
    "United States": ("US", "U.S.", "USA", "U.S.A.", "United States"),
    "United Kingdom": ("UK", "Britain", "Great Britain"),
    "United Arab Emirates": ("UAE",),
}

TIER_ONE_WEIGHT = 3  # chosen: a tier-one signal names a product directly, so one equals three tier-two; revisited at the day-30 look-back
TIER_TWO_WEIGHT = 1  # chosen: the unit the tier-one weight is measured in; equal scores rank the tier-one lead first (draft.py)
NAMES_NO_PRODUCT = {"no named product", "digital payments platform", "global payment acceptance"}  # a story saying only these cannot show a product is absent

_MARKET_PRODUCTS = {  # signal types that point at a place named in the quote
    "new_country": "Local acquiring",
    "expansion_guidance": "Local acquiring",
    "new_licence": "Processing in that jurisdiction",
    "rival_provider_named": "A second provider for that region",
}
_PRODUCT_TYPES = {  # signal types that point at one product whatever the quote says
    "agentic_commerce_launch": "Agentic commerce support",
    "payments_hiring": "Smart Approvals",
    "fraud_or_chargeback_initiative": "Fraud Shield",
}
_PRODUCT_ROWS = {  # the coverage row each product is covered by
    "Agentic commerce support": "agentic_commerce",
    "Smart Approvals": "smart-approvals",
    "Fraud Shield": "fraud-shield",
    "Payouts": "payouts",
}
METHOD_PRODUCT = "Alternative payment methods"
PRODUCTS_WITH_A_ROW = {*_MARKET_PRODUCTS.values(), *_PRODUCT_TYPES.values(), *_PRODUCT_ROWS, METHOD_PRODUCT}  # what a pass can name
_DECIDED_IN_FIND_ROW = {"new_payment_method_or_currency", "business_model_change"}
if set(_MARKET_PRODUCTS) | set(_PRODUCT_TYPES) | _DECIDED_IN_FIND_ROW != set(SignalType):
    raise RuntimeError("every signal type on the signal list needs a product here, and every type here must be on the list")
_SCOPED_ACQUIRING = re.compile(r"(?:\w+ )?acquiring in (?:the )?(.+)", re.IGNORECASE)


class CoverageRow(Record):
    kind: Literal["market", "method", "product"]
    key: str
    scope: Literal["country", "region", "global"]
    source_url: str
    fetched_at: AwareDatetime
    quote: str
    quote_verified: Literal[True]
    source_date: date | None = None
    countries: list[str] = []

    @model_validator(mode="after")
    def _country_market_needs_a_dated_item(self):
        if self.kind == "market" and self.scope == "country" and not (self.source_date and _NEWS in self.source_url):
            raise ValueError("a country-level acquiring row needs a dated newsroom item")
        return self


def _row(page: Page, kind: str, key: str, scope: str, quote: str, **fields) -> CoverageRow | None:
    if not verify_quote(quote, page.text):
        return None
    return CoverageRow(
        kind=kind, key=key, scope=scope, source_url=page.url, fetched_at=page.fetched_at,
        quote=quote, quote_verified=True, **fields,
    )


def _first_sentence(page: Page) -> str | None:
    return next((line for line in page.text.splitlines() if len(line) >= MIN_QUOTE_CHARS), None)


def _consumer_countries(page: Page) -> list[str]:
    lines = page.text.splitlines()
    for n, line in enumerate(lines[:-1]):
        if line.startswith("Consumer countries for "):
            return [name.strip() for name in lines[n + 1].split(",") if name.strip()]
    return []


def _method_row(page: Page, key: str) -> CoverageRow | None:
    countries, quote = _consumer_countries(page), _first_sentence(page)
    if not quote or not countries:  # no list of countries is unknown coverage, never worldwide
        return None
    scope = "country" if len(countries) == 1 else "region" if 1 < len(countries) < GLOBAL_COUNTRY_COUNT else "global"
    return _row(page, "method", key, scope, quote, countries=countries)


def _market_rows(page: Page) -> list[CoverageRow | None]:
    rows = []
    for line in page.text.splitlines():
        if match := _GLOBAL_COUNT.match(line):
            rows.append(_row(page, "market", match[1].replace(" ", "_"), "global", line))
        elif _REGIONS_LINE.match(line):
            rows += [_row(page, "market", region, "region", line) for region in _REGIONS]
    return rows


def _names(countries: set[str]) -> dict[str, str]:
    """Each way a page writes a country, mapped to the name its row is keyed on."""
    names = {name: name for name in countries}
    names.update({alias: name for name, aliases in _ALIASES.items() for alias in aliases})
    return names


def _news_date(page: Page) -> date | None:
    """The dateline in the text. These pages declare the site's last build as their publish date, so that is not used."""
    return next((found[0] for line in page.text.splitlines() if (found := _dates_in(line))), None)


def _acquiring_countries(sentence: str, names: dict[str, str]) -> set[str]:
    """Countries the sentence says the company acquires in: "acquiring licenses in France, the UK and Japan" or "US direct acquiring".

    Written as a list directly after the words, so a plan ("will be expanding into Brazil") or a
    place named for something else (the Georgia banking department, Bizum in Spain) does not count.
    """
    name = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    one = rf"(?:the )?(?:{name})"
    listed = re.finditer(rf"\bacquir(?:ing|er)(?: licen[cs]es?)? in ({one}(?:(?:, and |, | and ){one})*)", sentence)
    before = re.finditer(rf"(?<![\w-])({name})(?: direct| local)? acquiring\b", sentence)
    found = {match[1] for match in before}
    for match in listed:
        found |= {re.sub(r"^the ", "", part) for part in re.split(r", and |, | and ", match[1])}
    return {names[part] for part in found}


def _country_rows(pages: list[Page], countries: set[str]) -> list[CoverageRow | None]:
    """The newest dated newsroom sentence naming acquiring in a country, one row per country."""
    names = _names(countries)
    dated = [(day, page) for page in pages if _NEWS in page.url and (day := _news_date(page))]
    best: dict[str, CoverageRow | None] = {}
    for day, page in sorted(dated, key=lambda pair: pair[0]):
        for line in page.text.splitlines():
            for sentence in _SENTENCE.split(line):
                for country in sorted(_acquiring_countries(sentence, names)):  # a set's order changes with each process
                    best[country] = _row(page, "market", country, "country", sentence, source_date=day)
    return list(best.values())


def build_rows(pages: list[Page]) -> tuple[list[CoverageRow], int]:
    """Every row the saved pages support, and how many candidate rows were dropped."""
    methods, products, markets = [], [], []
    for page in pages:
        path = page.url.split("www.acmepay.example", 1)[-1]
        slug = path.rsplit("/", 1)[-1]
        if method := _METHOD.search(path):
            methods.append(_method_row(page, method[1]))
        elif path == _COVERAGE_PAGE:
            markets += _market_rows(page)
        elif product := _PRODUCT.search(path):
            if quote := _first_sentence(page):
                products.append(_row(page, "product", product[1], "global", quote))
        for prefix, key in _NEWS_PRODUCTS.items():
            if slug.startswith(prefix) and (quote := _first_sentence(page)):
                products.append(_row(page, "product", key, "global", quote, source_date=_news_date(page)))
    countries = {name for row in methods if row for name in row.countries}
    candidates = markets + _country_rows(pages, countries) + methods + products
    rows = [row for row in candidates if row]
    return rows, len(candidates) - len(rows)


def load_coverage(path: Path = COVERAGE, today: date | None = None) -> list[CoverageRow]:
    """The table, refusing it whole if any row has missed its monthly read."""
    rows = [CoverageRow.model_validate(row) for row in json.loads(path.read_text(encoding="utf-8"))]
    oldest_allowed = (today or datetime.now(UTC).date()) - timedelta(days=MAX_AGE_DAYS)
    stale = [row.source_url for row in rows if row.fetched_at.date() < oldest_allowed]
    if stale:
        raise ValueError(f"{len(stale)} coverage rows older than {MAX_AGE_DAYS} days, first {stale[0]}: delete data/cache and run backbook fetch")
    return rows


def _squeezed(text: str) -> str:
    return re.sub(r"[\s_-]+", "", text).lower()


def _market_row(quote: str, rows: list[CoverageRow]) -> CoverageRow | None:
    """The row of the one country the quote names. Two places could mean either, and regions list no countries: both stay unknown."""
    countries = {row.key: row for row in rows if row.kind == "market" and row.scope == "country"}
    names = _names(set(countries) | {name for row in rows for name in row.countries})  # the wider list, so a country with no row still counts as named
    name = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    named = {names[match[1]] for match in re.finditer(rf"(?<![\w-])({name})(?![\w-])", quote)}
    return countries.get(next(iter(named))) if len(named) == 1 else None


def _method_row_named(quote: str, rows: list[CoverageRow]) -> CoverageRow | None:
    """The one method the quote names. Only capitalised words count, and a sentence's first word only with a capital of its own,

    so "ideal", "visas" and "Discover new ways" are not iDEAL, Visa or Discover. Two methods could mean either: unknown, and that
    includes one a sentence's first word might be naming. A full stop after an abbreviation reads as a sentence end, so a method
    straight after "U.S." stays unknown too: the safe side.
    """
    words, capitalised, named = [], [], []
    for sentence in _SENTENCE.split(quote):
        for n, word in enumerate(re.findall(r"[\w-]+", sentence)):
            words.append(word)
            capitalised.append(word != word.lower())
            named.append(word != word.lower() and (n > 0 or word != word.capitalize()))

    def methods_in(counted: list[bool]) -> list[CoverageRow]:
        runs = {
            _squeezed("".join(words[start : start + size]))
            for size in (1, 2, 3)
            for start in range(len(words) - size + 1)
            if all(counted[start : start + size])
        }
        return [row for row in rows if row.kind == "method" and _squeezed(row.key) in runs]

    certain, possible = methods_in(named), methods_in(capitalised)
    return certain[0] if len(certain) == 1 and len(possible) == 1 else None


def find_row(signal: Signal, rows: list[CoverageRow]) -> tuple[str, CoverageRow | None]:
    """The product a signal points at, and the coverage row that says the company sells it. No row means unknown."""
    kind = signal.signal_type.value
    if kind in _MARKET_PRODUCTS:
        return _MARKET_PRODUCTS[kind], _market_row(signal.quote, rows)
    if kind == "new_payment_method_or_currency":  # the table names methods, never currencies, so a currency stays unknown
        return METHOD_PRODUCT, _method_row_named(signal.quote, rows)
    if kind == "business_model_change":
        quote = signal.quote.lower()
        product = "Payouts" if "marketplace" in quote else "Smart Approvals" if "subscription" in quote else None
    else:
        product = _PRODUCT_TYPES[kind]
    if product is None:
        return SIGNAL_PRODUCT[signal.signal_type], None
    return product, next((row for row in rows if row.kind == "product" and row.key == _PRODUCT_ROWS[product]), None)


def _acquiring_in_use(country: str, account: Account, rows: list[CoverageRow]) -> bool | None:
    """Whether the story has the company acquiring in this country. Plain "acquiring" or a region cannot say which countries."""
    names = _names({row.key for row in rows if row.kind == "market" and row.scope == "country"})
    places = []
    for held in account.products_in_use:
        if "acquiring" in held.lower():
            match = _SCOPED_ACQUIRING.fullmatch(held)
            places.append(names.get(match[1]) if match else None)
    if country in places:
        return True
    return None if None in places else False


def _in_use(row: CoverageRow, account: Account, rows: list[CoverageRow]) -> bool | None:
    if all(held in NAMES_NO_PRODUCT for held in account.products_in_use):
        return None
    if row.kind == "market":
        return _acquiring_in_use(row.key, account, rows)
    return any(_squeezed(row.key) in _squeezed(held) for held in account.products_in_use)


def cross_reference(signal: Signal, account: Account, rows: list[CoverageRow]) -> CrossReference:
    """Pass, fail or unknown for one signal, from the coverage table and the merchant's public customer story."""
    product, row = find_row(signal, rows)
    base = {"signal_id": signal.signal_id, "account_id": signal.account_id, "product": product}
    if row is None:
        reason = f"No coverage row for what this signal points at ({product}); missing from the table is unknown, never covered."
        return CrossReference(**base, result="unknown", reason=reason)
    in_use = _in_use(row, account, rows)
    result = "fail" if in_use else "pass" if in_use is False else "unknown"
    reason = {
        "pass": f"Coverage row {row.key} says the company sells it, and {account.name}'s public customer story does not list it.",
        "fail": f"{account.name}'s public customer story already lists it.",
        "unknown": f"Coverage row {row.key} says the company sells it, but {account.name}'s public customer story cannot say whether it is in use there.",
    }[result]
    return CrossReference(
        **base, result=result, covered=True, in_use=in_use, coverage_url=row.source_url, coverage_fetched_at=row.fetched_at, reason=reason
    )


def account_score(signals: list[Signal], as_of: date) -> int:
    """One merchant's score over the window: accounts with several signals rank first."""
    oldest = as_of - timedelta(days=WINDOW_DAYS)
    return sum(TIER_ONE_WEIGHT if s.tier == 1 else TIER_TWO_WEIGHT for s in signals if oldest <= s.signal_date <= as_of)


def read_accounts() -> dict[str, Account]:
    accounts = TypeAdapter(list[Account]).validate_json((data_dir() / "accounts.json").read_bytes())
    return {account.account_id: account for account in accounts}


def read_signals() -> SignalSet:
    """The set xref and draft work from. It must be the union of the run files, because draft dates its leads from those files,

    so a re-run that stopped part-way cannot be drafted from.
    """
    path = signals_path(DEFAULT_MODEL)
    saved = SignalSet.model_validate_json(path.read_bytes())
    if union(read_set(saved.set_id)) != saved:
        raise ValueError(
            f"{path.name} is not the union of the run files of {saved.set_id}: run `backbook extract` again if that set is the current prompt's, "
            f"accept what is there with `backbook ensemble --set {saved.set_id} --allow-incomplete`, or restore both from git"
        )
    if not saved.complete:
        print(f"warning: {path.name} holds an incomplete set, accepted by hand", file=sys.stderr)
    return saved


def crossrefs_path() -> Path:
    return data_dir() / "crossrefs.json"


def write_crossrefs() -> int:
    """Every signal gets one row. Unknown stays in this file and goes no further."""
    signals, accounts = read_signals().signals, read_accounts()
    rows = load_coverage(data_dir() / "coverage.json")
    results = [cross_reference(signal, accounts[signal.account_id], rows) for signal in signals]
    body = ",\n".join(result.model_dump_json() for result in results)
    crossrefs_path().write_text(f"[\n{body}\n]\n", encoding="utf-8")
    counts = ", ".join(f"{name} {sum(r.result == name for r in results)}" for name in ("pass", "fail", "unknown"))
    print(f"wrote {crossrefs_path().name}: {len(results)} signals, {counts}")
    return 0


def _coverage_pages() -> list[Page]:
    return [page for page in cached_coverage().pages if page.readable]


def selfcheck(rows: list[CoverageRow], pages: list[Page]) -> list[str]:
    """Everything wrong with the table; empty means every quote is on its saved page."""
    by_url = {page.url: page for page in pages}
    names = _names({row.key for row in rows if row.kind == "market"} | {name for row in rows for name in row.countries})
    problems = [f"{len(rows)} rows, want at least {MIN_ROWS}"] if len(rows) < MIN_ROWS else []
    for row in rows:
        page = by_url.get(row.source_url)
        if page is None:
            problems.append(f"{row.kind} {row.key}: page not in the cache; run backbook fetch")
        elif not verify_quote(row.quote, page.text):
            problems.append(f"{row.kind} {row.key}: quote not on {row.source_url}")
        elif missing := [name for name in row.countries if not verify_quote(name, page.text)]:
            problems.append(f"{row.kind} {row.key}: {missing} not on {row.source_url}")
        elif row.kind == "market" and row.scope == "country" and row.key not in _acquiring_countries(row.quote, names):
            problems.append(f"market {row.key}: its quote does not name acquiring in it")
    return problems


def _counts(rows: list[CoverageRow]) -> str:
    return ", ".join(
        f"{kind} {sum(r.kind == kind for r in rows)}" for kind in ("market", "method", "product")
    ) + f"; {sum(r.kind == 'market' and r.scope == 'country' for r in rows)} country-level acquiring"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        if args == ["--selfcheck"]:
            rows = load_coverage()
            problems = selfcheck(rows, _coverage_pages())
            print("\n".join(problems) if problems else f"ok: {len(rows)} rows, 0 failing the quote guard ({_counts(rows)})")
            return 1 if problems else 0
        if args == ["--signals"]:
            return write_crossrefs()
    except (OSError, ValueError) as exc:  # a table past its monthly read among them; nothing has been written
        print(f"xref refused: {exc}", file=sys.stderr)
        return 1
    if args:
        print("usage: backbook xref [--selfcheck | --signals]", file=sys.stderr)
        return 2
    rows, failed = build_rows(_coverage_pages())
    if len(rows) < MIN_ROWS:  # a clean checkout has no cache; never overwrite the table with a fraction of it
        print(f"{len(rows)} rows from the saved pages, want at least {MIN_ROWS}: run backbook fetch first", file=sys.stderr)
        return 1
    body = ",\n".join(row.model_dump_json() for row in rows)
    COVERAGE.write_text(f"[\n{body}\n]\n", encoding="utf-8")
    print(f"wrote {COVERAGE.name}: {len(rows)} rows ({_counts(rows)}); {failed} dropped")
    return 0
