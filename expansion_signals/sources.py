"""expansion-signals sources: each named customer's own press page, found from its home page, written as accounts for the existing stages.

  expansion-signals sources --max-usd 1          up to 25 customers from data/customers.json into data/accounts.json
  expansion-signals sources --max 60 --max-usd 1 up to 60 (ceiling 100)

A customer's site is the one the page that names it gives. When that page gives none, the model names the site it
knows for the customer, then the customer's name as a .com is tried; a guessed site is read only when its home page
names the customer and the model, shown that home page beside the sentence that named the customer, says it is the
same organisation, so a company sharing its name is not read in its place. Without --max-usd nothing is guessed.
"Not found" always carries its reason and is tried again on the next run. A row a person struck (kept false, with a
reason of their own) is never touched.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata
import urllib.parse

from pydantic import BaseModel, Field, TypeAdapter

from expansion_signals import model as model_call
from expansion_signals.ensemble import DEFAULT_MODEL
from expansion_signals.extract import PRICE_PER_MTOK, Spend
from expansion_signals.fetch import Fetcher, Page, article_links
from expansion_signals.guard import normalize
from expansion_signals.paths import data_dir
from expansion_signals.schemas import (
    MAX_CUSTOMERS,
    Account,
    NamedCustomer,
    ProbeLink,
    positive_cap,
)
from expansion_signals.site import as_domain, fetcher_for, home_page, hosts_for, pick
from expansion_signals.vendor import VENDOR

DEFAULT_CUSTOMERS = 25  # at the 5 s delay and up to 31 requests each, about an hour for the later fetch
NOT_FOUND = "not found: "  # the prefix of a reason this stage wrote; any other reason on a struck row is a person's
PRESS_PATH = re.compile(r"/(news|newsroom|press|press-releases|media|blog)(/|$)")
GUESSES = ("newsroom", "news", "press", "blog")
SUFFIX = re.compile(r"\b(inc|ltd|llc|plc|gmbh|corp|corporation|limited|co|sa|ag|nv|bv)\b\.?$")


HOME_CHARS = 2000  # of the home page's visible text shown for the same-organisation check; a home page says who it is near the top

SITE_SYSTEM = """You name the website of a company that another company's public page names as its customer.

Give the domain of the customer's own main website, such as example.com: the one you are sure belongs to this customer and not to another organisation with a similar name. If you are not sure, give null."""

SITE_USER = """Customer: {name}
Named as a customer of: {vendor}
Page: {url}
Sentence: {quote}"""

SAME_SYSTEM = """You decide whether a website belongs to a given company.

You get the sentence from another company's page that names the company as its customer, and the title and opening text of a website's home page. Answer same: true only when the home page is that company's own website, not the site of another organisation that shares or resembles its name. Give a one-sentence reason."""

SAME_USER = """Customer: {name}
Named as a customer of: {vendor}
Sentence: {quote}

Home page: {url}
Title: {title}

{text}"""


class SiteAnswer(BaseModel):
    domain: str | None


class SameAnswer(BaseModel):
    same: bool
    reason: str = Field(min_length=1)


class Checker:
    """The model that guesses a customer's site and confirms a guessed site is the customer's, inside one spending cap."""

    def __init__(self, model: str, cap: float):
        self.model, self.spend, self.api = model, Spend(model, cap), model_call.client()

    def ask[T: BaseModel](self, system: str, user: str, shape: type[T]) -> tuple[T | None, str | None]:
        if self.spend.exhausted():
            return None, "spending cap reached"
        answer, error, usage = model_call.call_model(self.api, self.model, system, user, shape)
        if usage:
            self.spend.add(usage)
        return answer, error


def link(page: Page) -> ProbeLink:
    return ProbeLink(
        url=page.url, robots=page.robots, probed_at=page.fetched_at, final_url=page.final_url, status=page.status,
        bytes=len(page.body.encode()), visible_chars=len(page.text), error=page.error,
    )


TITLE = re.compile(r"<title[^>]*>(.*?)</title>|<meta[^>]+property=[\"']og:site_name[\"'][^>]+content=[\"']([^\"']+)", re.IGNORECASE | re.DOTALL)
PRESS_HOSTS = ("newsroom", "news", "press", "ir", "investors", "corporate", "media")  # where a company keeps its announcements off its main site


def names_customer(name: str, home: Page) -> bool:
    """The same-name guard: the home page names the customer, in its visible text, its title or its site name, with or without a legal suffix."""
    shown = " ".join([home.text, *(part for match in TITLE.finditer(home.body) for part in match.groups() if part)])
    page, full = normalize(shown), normalize(name)
    short = normalize(SUFFIX.sub("", full).strip())
    return any(f" {words} " in f" {page} " for words in {full, short} if words)


def press_hosts(home: Page, domain: str) -> set[str]:
    """The customer's own hosts that may hold its press: its domain, the usual press subdomains, and any subdomain its home page links."""
    bare = domain.removeprefix("www.")
    linked = {urllib.parse.urlsplit(link).hostname or "" for link in home.links}
    return hosts_for(bare) | {f"{sub}.{bare}" for sub in PRESS_HOSTS} | {host for host in linked if host.endswith(f".{bare}")}


def press_page(fetcher: Fetcher, customer_id: str, home: Page, domain: str) -> Page | None:
    """The first press list that links articles: a press link on the home page, a press subdomain, else the usual paths."""
    root = (home.final_url or home.url).split("/", 3)[:3]
    bare = domain.removeprefix("www.")
    on_hosts = [link for link in home.links if (urllib.parse.urlsplit(link).hostname or "") in fetcher.hosts]
    candidates = (
        pick(on_hosts, PRESS_PATH, 4)
        + [f"https://{sub}.{bare}/" for sub in PRESS_HOSTS]
        + [f"{'/'.join(root)}/{guess}/" for guess in GUESSES]
    )
    for url in dict.fromkeys(candidates):
        page = fetcher.page(customer_id, "press", url)
        if page.readable and article_links(page, under_list=True):
            return page
    return None


def products_in_use(customer: NamedCustomer, story: Page) -> list[str]:
    """The products the model said the evidence names, kept only when the evidence page's text holds them."""
    text = f" {normalize(story.text)} "
    return [name for name in customer.products_named if f" {normalize(name)} " in text]


def domain_guesses(name: str) -> list[str]:
    """When the page that names a customer gives no site: its name as a .com, with and without hyphens, accents dropped."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    words = normalize(SUFFIX.sub("", normalize(plain)).strip()).split()
    return list(dict.fromkeys(guess for guess in ("".join(words) + ".com", "-".join(words) + ".com") if guess != ".com"))


def guessed_sites(checker: Checker, customer: NamedCustomer) -> tuple[list[str], str | None]:
    """The site the model names for the customer, then its name as a .com; and the model's error, if it gave one."""
    site, error = checker.ask(SITE_SYSTEM, SITE_USER.format(name=customer.name, vendor=VENDOR.name, url=customer.evidence.url, quote=customer.evidence.quote), SiteAnswer)
    named = as_domain(site.domain) if site else None
    return list(dict.fromkeys(([named] if named else []) + domain_guesses(customer.name))), error


def other_organisation(checker: Checker, customer: NamedCustomer, home: Page) -> str | None:
    """Why a guessed site is not the customer's, or None when the model, shown its home page, says it is."""
    title = next((part.strip() for match in TITLE.finditer(home.body) for part in match.groups() if part), "")
    user = SAME_USER.format(name=customer.name, vendor=VENDOR.name, quote=customer.evidence.quote, url=home.final_url or home.url, title=title, text=home.text[:HOME_CHARS])
    answer, error = checker.ask(SAME_SYSTEM, user, SameAnswer)
    if error:
        return f"not checked as the same organisation ({error})"
    return None if answer.same else f"another organisation: {answer.reason}"


def account_for(customer: NamedCustomer, checker: Checker | None) -> Account:
    def missing(reason: str) -> Account:
        return Account(account_id=customer.customer_id, name=customer.name, country="unknown", is_us=False, customer_story=customer.evidence.url,
                       links=[], kept=False, strike_reason=NOT_FOUND + reason)  # fmt: skip

    tried = []
    if customer.domain:
        sites, guessed = [customer.domain], False
    elif checker is None:
        return missing("the page that names it gives no site, and a guessed site needs --max-usd for the same-organisation check")
    else:
        (sites, error), guessed = guessed_sites(checker, customer), True
        tried += [f"site not named by the model ({error})"] if error else []
    for domain in sites:
        fetcher = fetcher_for(domain)
        home = home_page(fetcher, customer.customer_id, "press", domain)
        if not home.readable:
            tried.append(f"{domain}: home page not read ({home.robots}, status {home.status}, {home.error or 'no error'})")
        elif not names_customer(customer.name, home):
            tried.append(f"home page of {domain} does not name {customer.name}")
        elif guessed and (why := other_organisation(checker, customer, home)):
            tried.append(f"{domain}: {why}")
        else:
            break
    else:
        return missing("; ".join(tried) or "no domain to try")
    fetcher = Fetcher(press_hosts(home, domain))
    press = press_page(fetcher, customer.customer_id, home, domain)
    if press is None:
        return missing(f"no press page with articles on {domain}")
    story = Fetcher({customer.evidence.url.split("/")[2]}).page(customer.customer_id, "customer_story", customer.evidence.url)
    return Account(
        account_id=customer.customer_id, name=customer.name, country="unknown", is_us=False, customer_story=customer.evidence.url,
        links=[link(press), link(story)], products_in_use=products_in_use(customer, story), kept=True,
    )


def accounts_path():
    return data_dir() / "accounts.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="expansion-signals sources")
    parser.add_argument("--max", type=int, default=DEFAULT_CUSTOMERS)
    parser.add_argument("--max-usd", type=float, help="lets the model guess a site the customer's page does not give, and check it")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args(argv or [])
    if not 1 <= args.max <= MAX_CUSTOMERS:
        print(f"--max is 1 to {MAX_CUSTOMERS}", file=sys.stderr)
        return 2
    if args.max_usd is not None and (not positive_cap(args.max_usd) or args.model not in PRICE_PER_MTOK):
        print(f"--max-usd needs a positive CAP and a model in {sorted(PRICE_PER_MTOK)}", file=sys.stderr)
        return 2
    if args.max_usd is not None and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set for this command", file=sys.stderr)
        return 2
    try:
        customers = TypeAdapter(list[NamedCustomer]).validate_json((data_dir() / "customers.json").read_bytes())[: args.max]
    except FileNotFoundError:
        print("no customers.json: run expansion-signals customers DOMAIN first", file=sys.stderr)
        return 3
    existing = {a.account_id: a for a in TypeAdapter(list[Account]).validate_json(accounts_path().read_bytes())} if accounts_path().exists() else {}
    rows, found, struck = dict(existing), 0, 0
    checker = Checker(args.model, args.max_usd) if args.max_usd is not None else None
    for customer in customers:
        held = existing.get(customer.customer_id)
        if held and (held.kept or not (held.strike_reason or "").startswith(NOT_FOUND)):  # found before, or struck by a person: kept as it is
            struck += not held.kept
            found += held.kept
            continue
        row = account_for(customer, checker)
        rows[customer.customer_id] = row
        found += row.kept
        print(f"  {customer.customer_id:<24} {'press ' + row.links[0].url if row.kept else row.strike_reason}")
    accounts_path().write_text(TypeAdapter(list[Account]).dump_json(list(rows.values()), indent=2).decode() + "\n", encoding="utf-8")
    spent = f"; spent ${checker.spend.dollars:.3f}" if checker else "; no site guessed (no --max-usd)"
    print(f"wrote {accounts_path().name}: {found} of {len(customers)} customers with a press page; {struck} struck by a person and left as they were{spent}")
    return 0
