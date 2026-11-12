"""backbook customers DOMAIN: the customers a company's own public pages name, each with a sentence found whole on the page.

  backbook customers acme.example --max-usd 1          reads up to 40 pages, writes data/customers.json
  backbook customers acme.example --max-usd 1 --dry-run   lists the pages it would read; no model call

The model proposes; the quote check decides. A name is kept only when its quote is on the page that was read and
the quote holds the name. A partner, an integration, an investor or a rival is not a customer, and the prompt says so;
what slips through is shown with its quote for a person to strike in accounts.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.parse
from datetime import UTC, datetime

from pydantic import BaseModel, Field, TypeAdapter

from backbook import model as model_call
from backbook.ensemble import DEFAULT_MODEL
from backbook.extract import PRICE_PER_MTOK, Spend
from backbook.guard import normalize, verify_quote
from backbook.paths import data_dir
from backbook.schemas import Domain, EvidenceQuote, NamedCustomer, positive_cap
from backbook.site import fetcher_for, home_page, locale_of, pick, same_site_links, sitemap_urls

REFUSED = 3
MAX_PAGES = 40  # chosen: a customers index, its stories and a year of press releases; at the 5 s delay about four minutes
MAX_PAGE_CHARS = 20_000  # of visible text per call; a customers index is shorter, a long story is cut, not dropped
CUSTOMER_PATH = re.compile(r"/(customers?|clients?|testimonials?)(/|$)|customer-stor|case-stud|success-stor")
PRESS_PATH = re.compile(r"/(news|newsroom|press|press-releases)(/|$)")  # a company's own announcements name customers more often than its blog
BLOG_PATH = re.compile(r"/(blog|media|stories)(/|$)")

SYSTEM = """You read one page of a company's own website and list the companies the page names as its customers.

A customer buys or uses the company's products or services. These are not customers: an integration or technology partner, a reseller, an investor, a supplier, a competitor, the company itself, a customer of another company the page mentions (such as one it acquired), a company named only at an event or for an award, or a company named only as an example of a market.

For each customer, give:
- name: as the page writes it.
- domain: the customer's own website domain, only if the page links to it or writes it; otherwise null.
- quote: one sentence from the page, word for word, that names the customer and shows it uses this company's products. Prefer a sentence that names this company or its product. Never a sentence that names a person.
- products_named: the company's products this sentence or its paragraph says the customer uses, as the page writes them; empty if none.

List nothing you cannot quote from this page. An empty list is a correct answer."""

USER = """Company: {company} ({domain})
Page: {url}

{text}"""


class FoundCustomer(BaseModel):
    name: str = Field(min_length=1)
    domain: str | None
    quote: str = Field(min_length=1)
    products_named: list[str]


class CustomersAnswer(BaseModel):
    customers: list[FoundCustomer]


_PAIR = r"[A-Z][\w’'-]+\s+[A-Z][\w’'-]+"
_PERSON = re.compile(rf"\bsaid\s+{_PAIR}|\b({_PAIR}),?\s+(?:CEO|CTO|CFO|COO|CMO|Chief|Founder|Co-founder|President|Head|VP|Vice President|Director)\b|\b({_PAIR})\s+(?:of|from|at)\s+[A-Z]")


def names_a_person(quote: str, customer: str) -> bool:
    """A first-and-last-name pair before a title, after "said", or before "of/from/at <Company>". No record here holds a person."""
    return any(not (found := next((g for g in match.groups() if g), None)) or normalize(found) != normalize(customer) for match in _PERSON.finditer(quote))


def vendor_words(domain: str) -> list[str]:
    """The company's name and its products, from a confirmed or proposed profile when one exists, else the domain's first word."""
    words = [domain.split(".")[0]]
    path = data_dir() / "profile.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        words += [saved["company"].get("name") or "", *(product["name"] for product in saved["products"])]
    return [word for word in words if word]


def customer_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "customer"


def kept(found: FoundCustomer, page_text: str, url: str, read_at: datetime, vendor: list[str]) -> NamedCustomer | None:
    """The guards: the whole quote is on the page and names the customer; away from a customer-story page it also names the company
    or one of its products, so a customer of someone else the page mentions is not taken; and it names no person.
    A domain that is not a plain domain is dropped, not the customer."""
    if not verify_quote(found.quote, page_text) or normalize(found.name) not in normalize(found.quote):
        return None
    story_page = bool(CUSTOMER_PATH.search(urllib.parse.urlsplit(url).path.lower()))
    if not story_page and not any(f" {normalize(word)} " in f" {normalize(found.quote)} " for word in vendor):
        return None
    if names_a_person(found.quote, found.name):
        return None
    domain = (found.domain or "").lower().removeprefix("https://").removeprefix("http://").removeprefix("www.").strip("/") or None
    try:
        domain = TypeAdapter(Domain).validate_python(domain) if domain else None
    except ValueError:
        domain = None
    return NamedCustomer(
        customer_id=customer_id(found.name), name=found.name, domain=domain,
        evidence=EvidenceQuote(quote=found.quote, url=url, read_at=read_at), products_named=found.products_named,
    )


def pages_to_read(fetcher, domain: str, cap: int):
    """The home page, then customer pages before news pages, from the home page's links and the sitemap."""
    home = home_page(fetcher, "company", "company", domain)
    if not home.readable:
        return home, []
    urls, locale = same_site_links(home, domain) + sitemap_urls(fetcher, "company", home), locale_of(home.final_url or home.url)
    chosen = []
    for pattern in (CUSTOMER_PATH, PRESS_PATH, BLOG_PATH):
        chosen += [url for url in pick(urls, pattern, cap, locale) if url not in chosen]
    return home, [home.final_url or home.url, *chosen][:cap]


def customers_path():
    return data_dir() / "customers.json"


def write_customers(found: list[NamedCustomer]) -> None:
    customers_path().parent.mkdir(parents=True, exist_ok=True)
    customers_path().write_text(TypeAdapter(list[NamedCustomer]).dump_json(found, indent=2).decode() + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="backbook customers")
    parser.add_argument("domain")
    parser.add_argument("--name", help="the company's name, when its site does not make it plain")
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--pages", type=int, default=MAX_PAGES)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv or [])
    try:
        domain = TypeAdapter(Domain).validate_python(args.domain.lower().removeprefix("www."))
    except ValueError:
        print(f"not a domain: {args.domain!r}", file=sys.stderr)
        return 2
    if not 1 <= args.pages <= MAX_PAGES:
        print(f"--pages is 1 to {MAX_PAGES}", file=sys.stderr)
        return 2
    fetcher = fetcher_for(domain)
    home, urls = pages_to_read(fetcher, domain, args.pages)
    if not urls:
        print(f"customers refused: the home page of {domain} could not be read ({home.robots}, status {home.status}, {home.error or 'no error'}); nothing written", file=sys.stderr)
        return REFUSED
    print(f"{domain}: {len(urls)} pages to read")
    if args.dry_run:
        print("\n".join(urls))
        return 0
    if args.max_usd is None or not positive_cap(args.max_usd) or args.model not in PRICE_PER_MTOK:
        print(f"a paid run needs a positive --max-usd CAP and a model in {sorted(PRICE_PER_MTOK)}", file=sys.stderr)
        return 2
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set for this command", file=sys.stderr)
        return 2
    company = args.name or domain
    spend, api, vendor = Spend(args.model, args.max_usd), model_call.client(), vendor_words(domain)
    found: dict[str, NamedCustomer] = {}
    dropped = failed = 0
    queue = list(urls)
    for url in queue:
        if spend.exhausted():
            print(f"spending cap ${args.max_usd:.2f} reached; the pages after this were not read")
            break
        page = fetcher.page("company", "company", url)
        if not page.readable or not page.text:
            print(f"  not read: {url} ({page.robots}, status {page.status})")
            continue
        if CUSTOMER_PATH.search(urllib.parse.urlsplit(url).path.lower()):  # a customers index links its stories: read those before the news
            deeper = [link for link in pick(same_site_links(page, domain), CUSTOMER_PATH, args.pages, locale_of(url)) if link not in queue]
            queue[queue.index(url) + 1 : queue.index(url) + 1] = deeper
            del queue[args.pages :]
        answer, error, usage = model_call.call_model(api, args.model, SYSTEM, USER.format(company=company, domain=domain, url=url, text=page.text[:MAX_PAGE_CHARS]), CustomersAnswer)
        if usage:
            spend.add(usage)
        if error:
            failed += 1
            print(f"  model error on {url}: {error}")
            continue
        for proposed in answer.customers:
            customer = kept(proposed, page.text, page.final_url or url, page.fetched_at.astimezone(UTC) if page.fetched_at.tzinfo else page.fetched_at.replace(tzinfo=UTC), vendor)
            if customer is None:
                dropped += 1
            elif customer.customer_id not in found:
                found[customer.customer_id] = customer
    write_customers(sorted(found.values(), key=lambda c: c.customer_id))
    print(f"wrote {customers_path().name}: {len(found)} customers; {dropped} proposals dropped by the quote check; {failed} pages with a model error; spent ${spend.dollars:.3f}")
    return 1 if failed and not found else 0
