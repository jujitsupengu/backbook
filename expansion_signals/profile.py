"""expansion-signals profile DOMAIN: what a company sells, read from its own pages, and a signal list for a person to confirm.

  expansion-signals profile acme.example --max-usd 1   reads the home page and up to 12 product pages, writes data/profile.json
  expansion-signals profile --confirm                  a person has read profile.json: writes config/taxonomy.md, config/vendor.json
                                              and data/coverage.json from it, and marks it confirmed

Each product is kept only with a sentence found whole on the page it came from; that sentence becomes the product's
coverage row, so the cross-reference checks a lead against what the company's own site says it sells. No later stage
reads a list nobody confirmed: the signal list goes live only through --confirm.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import UTC

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from expansion_signals import model as model_call
from expansion_signals.ensemble import DEFAULT_MODEL
from expansion_signals.extract import PRICE_PER_MTOK, Spend
from expansion_signals.guard import verify_quote
from expansion_signals.paths import config_dir, data_dir
from expansion_signals.schemas import MAX_SIGNAL_TYPES, CompanyProfile, CompanyRef, Domain, EvidenceQuote, ProductLine, ProposedSignal, positive_cap
from expansion_signals.site import fetcher_for, home_page, locale_of, pick, same_site_links, sitemap_urls

REFUSED = 3
MAX_PAGES = 12  # the home page and the shortest product paths: a product index and its first pages
MAX_PAGE_CHARS = 6_000  # of each page's visible text; twelve pages stay well under one call's input
PRODUCT_PATH = re.compile(r"/(products?|platform|solutions?|features?|services?)(/|$)")

SYSTEM = f"""You read pages of one company's own website and describe what it sells, for its account managers.

Give, as JSON:
- name: the company's name as its site writes it.
- what_it_is: a few words completing "an account manager at ...", such as "a data platform company".
- customer_team: the team at a customer that buys from this company, such as "data team".
- products: each product or service the pages name. For each: name as written; words: one plain sentence on what it does; quote: one sentence from a page, word for word, naming the product; url: the page that sentence is on.
- signals: at most {MAX_SIGNAL_TYPES} kinds of dated news a customer announces about its own business on its press page or blog that open a conversation about one of these products. Choose news a business publishes: a new product, feature or app; entering a new country or market; a new sales channel; a new partnership or integration; a large rise in users or scale. Not internal work a business seldom announces, such as changing its tools or suppliers, and not bad news, such as a security incident or an outage. For each: name, a lower_case_word_name; tier, 1 when the news points straight at a product and 2 when it only suggests one; counts_when, one sentence saying what the announcement must say; keywords, a regular expression (case is ignored) that finds a paragraph of such news by the words an announcement uses, such as launches, introducing, now available or expands into; product, the name of one product above.

Use only what the pages say about the company. Quote nothing that is not on a page you were given."""

USER = """Domain: {domain}

{pages}"""

DISQUALIFIERS = """| Test | Yes means out |
|---|---|
| Is it generic growth news, such as a new office or a funding round, with no event that points at a product? | Generic growth news does not point at a product |
| Is it only a boast about volume or customers? | A volume figure does not point at a product |
| Is it about an executive being appointed or leaving? | It is about a person |
| Is it about a security incident? | An account manager does not open a sales conversation with it |
| Did it come from a technology-stack lookup? | It is not the customer's own announcement |
| Is it a social media post? | It is not one of the allowed pages |
| Does it lack a date? | It cannot be placed inside the 180 days |"""

TEMPLATE = (
    "Problem: the need its announcement shows that {product} meets. Say what {product} does, in plain words. "
    "Outcome: what the customer gets from {product}, rather than building or running it itself. "
    "Say it sits beside what it already runs with us. Ask whether a conversation about it would be useful."
)


class FoundProduct(BaseModel):
    name: str = Field(min_length=1)
    words: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    url: str


class ProfileAnswer(BaseModel):
    name: str = Field(min_length=1)
    what_it_is: str = Field(min_length=1)
    customer_team: str = Field(min_length=1)
    products: list[FoundProduct]
    signals: list[ProposedSignal]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "product"


def profile_path():
    return data_dir() / "profile.json"


def kept_profile(answer: ProfileAnswer, domain: str, pages: dict) -> tuple[CompanyProfile | None, list[str]]:
    """The guard: a product stays only with its quote whole on the page it names; a signal only if its product stayed."""
    notes, products = [], []
    for found in answer.products:
        page = pages.get(found.url)
        if page is None or not verify_quote(found.quote, page.text):
            notes.append(f"dropped product {found.name!r}: its quote is not on {found.url}")
            continue
        if found.name not in {p.name for p in products} and slug(found.name) not in {p.key for p in products}:
            read_at = page.fetched_at if page.fetched_at.tzinfo else page.fetched_at.replace(tzinfo=UTC)
            products.append(ProductLine(name=found.name, key=slug(found.name), words=found.words, evidence=EvidenceQuote(quote=found.quote, url=found.url, read_at=read_at)))
    names = {p.name for p in products}
    signals = []
    for signal in answer.signals:
        if signal.product not in names:
            notes.append(f"dropped signal {signal.name!r}: it points at {signal.product!r}, which no kept product is")
        elif signal.name not in {s.name for s in signals}:
            signals.append(signal)
    if len(signals) > MAX_SIGNAL_TYPES:
        notes.append(f"kept the first {MAX_SIGNAL_TYPES} of {len(signals)} signal types: the label page types a signal with one key each")
        signals = signals[:MAX_SIGNAL_TYPES]
    if not products or not signals:
        return None, [*notes, "no product with a quote, or no signal pointing at one: nothing to confirm"]
    company = CompanyRef(domain=domain, name=answer.name)
    return CompanyProfile(company=company, what_it_is=answer.what_it_is, customer_team=answer.customer_team, products=products, signals=signals), notes


def taxonomy_text(profile: CompanyProfile) -> str:
    """The signal list in the format every stage reads (schemas.py): the table, the disqualifiers, the keywords and the products."""
    name = profile.company.name
    cell = lambda text: text.replace("|", "/").replace("\n", " ")  # noqa: E731 - a table cell cannot hold a pipe or a line break
    rows = "\n".join(f"| {s.tier} | {s.name} | {cell(s.product)} | {cell(s.counts_when)} |" for s in profile.signals)
    keys = {p.name: p.key for p in profile.products}
    keywords = "\n".join(f"{s.name}: {s.keywords}" for s in profile.signals)
    routes = "\n".join(f"{s.name}: row {keys[s.product]} -> {s.product}" for s in profile.signals)
    return f"""# The signal list

Proposed by a model from {name}'s own pages and confirmed by a person with `expansion-signals profile --confirm`. Each row of the table below becomes one allowed value of the extractor's signal type.

A signal is a public, dated announcement by an existing customer that opens a sales conversation.

## Signal types

| Tier | Type | Product it points at | It counts when |
|---|---|---|---|
{rows}

## Disqualifiers

Answer each one. A yes throws the item out, even if it looks like a signal.

{DISQUALIFIERS}

## Ideal customer

| Field | Value |
|---|---|
| Floor | The customer buys from {name} today |
| Owning function | A role, such as the {profile.customer_team}, never a named person |
| Timing triggers | The tier-one signals above |
| Disqualifiers | The tests above |

## Keywords

A paragraph enters the pool only if one of these patterns finds it (case ignored).

```
{keywords}
```

## Products

What each type points at, and the coverage row that says the company sells it.

```
{routes}
```
"""


def vendor_json(profile: CompanyProfile) -> dict:
    return {
        "name": profile.company.name, "domain": profile.company.domain, "what_it_is": profile.what_it_is, "customer_team": profile.customer_team,
        "products": {p.name: {"template": TEMPLATE.format(product=p.name), "words": p.words} for p in profile.products},
    }


def coverage_rows(profile: CompanyProfile) -> list[dict]:
    """One product row per product, from its own quote: what the cross-reference reads as "the company sells it"."""
    return [
        {"kind": "product", "key": p.key, "scope": "global", "source_url": p.evidence.url, "fetched_at": p.evidence.read_at.isoformat().replace("+00:00", "Z"),
         "quote": p.evidence.quote, "quote_verified": True, "source_date": None, "countries": []}
        for p in profile.products
    ]


def confirm() -> int:
    try:
        profile = CompanyProfile.model_validate_json(profile_path().read_bytes())
    except FileNotFoundError:
        print(f"no {profile_path()}: run expansion-signals profile DOMAIN first", file=sys.stderr)
        return REFUSED
    except ValidationError as exc:
        print(f"confirm refused, nothing written: {exc.errors()[0]['msg']}", file=sys.stderr)
        return REFUSED
    config_dir().mkdir(parents=True, exist_ok=True)
    (config_dir() / "taxonomy.md").write_text(taxonomy_text(profile), encoding="utf-8")
    (config_dir() / "vendor.json").write_text(json.dumps(vendor_json(profile), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (data_dir() / "coverage.json").write_text("[\n" + ",\n".join(json.dumps(row) for row in coverage_rows(profile)) + "\n]\n", encoding="utf-8")
    profile_path().write_text(profile.model_copy(update={"confirmed": True}).model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"confirmed: {len(profile.signals)} signal types and {len(profile.products)} products for {profile.company.name}; wrote taxonomy.md, vendor.json and coverage.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="expansion-signals profile")
    parser.add_argument("domain", nargs="?")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv or [])
    if args.confirm:
        return confirm()
    try:
        domain = TypeAdapter(Domain).validate_python((args.domain or "").lower().removeprefix("www."))
    except ValueError:
        print(f"usage: expansion-signals profile DOMAIN --max-usd CAP | expansion-signals profile --confirm (got {args.domain!r})", file=sys.stderr)
        return 2
    fetcher = fetcher_for(domain)
    home = home_page(fetcher, "company", "company", domain)
    if not home.readable:
        print(f"profile refused: the home page of {domain} could not be read ({home.robots}, status {home.status}); nothing written", file=sys.stderr)
        return REFUSED
    urls = same_site_links(home, domain) + sitemap_urls(fetcher, "company", home)
    urls = [url for url in urls if "/blog" not in url.lower()]  # a blog post about a product is not the product page
    chosen = [home.final_url or home.url, *pick(urls, PRODUCT_PATH, MAX_PAGES - 1, locale_of(home.final_url or home.url))]
    print(f"{domain}: {len(chosen)} pages to read")
    if args.dry_run:
        print("\n".join(chosen))
        return 0
    if args.max_usd is None or not positive_cap(args.max_usd) or args.model not in PRICE_PER_MTOK:
        print(f"a paid run needs a positive --max-usd CAP and a model in {sorted(PRICE_PER_MTOK)}", file=sys.stderr)
        return 2
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set for this command", file=sys.stderr)
        return 2
    pages = {}
    for url in chosen:
        page = fetcher.page("company", "company", url)
        if page.readable and page.text:
            pages[url] = page
    text = "\n\n".join(f"=== {url}\n{page.text[:MAX_PAGE_CHARS]}" for url, page in pages.items())
    spend = Spend(args.model, args.max_usd)
    answer, error, usage = model_call.call_model(model_call.client(), args.model, SYSTEM, USER.format(domain=domain, pages=text), ProfileAnswer)
    if usage:
        spend.add(usage)
    if error:
        print(f"profile stopped, nothing written: {error}", file=sys.stderr)
        return 1
    profile, notes = kept_profile(answer, domain, pages)
    print(*notes, sep="\n") if notes else None
    if profile is None:
        return 1
    profile_path().parent.mkdir(parents=True, exist_ok=True)
    profile_path().write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
    for product in profile.products:
        print(f"  product {product.name}: \"{product.evidence.quote}\"")
    for signal in profile.signals:
        print(f"  signal {signal.name} (tier {signal.tier}) -> {signal.product}: {signal.counts_when}")
    print(f"wrote {profile_path().name}, not confirmed; spent ${spend.dollars:.3f}. Read it, edit it if needed, then run `expansion-signals profile --confirm`.")
    return 0
