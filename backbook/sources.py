"""backbook sources: each named customer's own press page, found from its home page, written as accounts for the existing stages.

  backbook sources            up to 25 customers from data/customers.json into data/accounts.json
  backbook sources --max 60   up to 60 (ceiling 100)

A customer whose home page does not name it is "not found", so a company sharing its name is never read in its place.
When the page that names the customer gives no site, its name as a .com is tried under the same guard.
"Not found" always carries its reason and is tried again on the next run. A row a person struck (kept false, with a
reason of their own) is never touched. No model is called.
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.parse

from pydantic import TypeAdapter

from backbook.fetch import Fetcher, Page, article_links
from backbook.guard import normalize
from backbook.paths import data_dir
from backbook.schemas import MAX_CUSTOMERS, Account, NamedCustomer, ProbeLink
from backbook.site import fetcher_for, home_page, hosts_for, pick

DEFAULT_CUSTOMERS = 25  # at the 5 s delay and up to 31 requests each, about an hour for the later fetch
NOT_FOUND = "not found: "  # the prefix of a reason this stage wrote; any other reason on a struck row is a person's
PRESS_PATH = re.compile(r"/(news|newsroom|press|press-releases|media|blog)(/|$)")
GUESSES = ("newsroom", "news", "press", "blog")
SUFFIX = re.compile(r"\b(inc|ltd|llc|plc|gmbh|corp|corporation|limited|co|sa|ag|nv|bv)\b\.?$")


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
    """When the page that names a customer gives no site: its name as a .com, with and without hyphens. The same-name guard decides."""
    words = normalize(SUFFIX.sub("", normalize(name)).strip()).split()
    return list(dict.fromkeys(guess for guess in ("".join(words) + ".com", "-".join(words) + ".com") if guess != ".com"))


def account_for(customer: NamedCustomer) -> Account:
    def missing(reason: str) -> Account:
        return Account(account_id=customer.customer_id, name=customer.name, country="unknown", is_us=False, customer_story=customer.evidence.url,
                       links=[], kept=False, strike_reason=NOT_FOUND + reason)  # fmt: skip

    tried = []
    for domain in [customer.domain] if customer.domain else domain_guesses(customer.name):
        fetcher = fetcher_for(domain)
        home = home_page(fetcher, customer.customer_id, "press", domain)
        if not home.readable:
            tried.append(f"{domain}: home page not read ({home.robots}, status {home.status}, {home.error or 'no error'})")
        elif not names_customer(customer.name, home):
            tried.append(f"home page of {domain} does not name {customer.name}")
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
    parser = argparse.ArgumentParser(prog="backbook sources")
    parser.add_argument("--max", type=int, default=DEFAULT_CUSTOMERS)
    args = parser.parse_args(argv or [])
    if not 1 <= args.max <= MAX_CUSTOMERS:
        print(f"--max is 1 to {MAX_CUSTOMERS}", file=sys.stderr)
        return 2
    try:
        customers = TypeAdapter(list[NamedCustomer]).validate_json((data_dir() / "customers.json").read_bytes())[: args.max]
    except FileNotFoundError:
        print("no customers.json: run backbook customers DOMAIN first", file=sys.stderr)
        return 3
    existing = {a.account_id: a for a in TypeAdapter(list[Account]).validate_json(accounts_path().read_bytes())} if accounts_path().exists() else {}
    rows, found, struck = dict(existing), 0, 0
    for customer in customers:
        held = existing.get(customer.customer_id)
        if held and (held.kept or not (held.strike_reason or "").startswith(NOT_FOUND)):  # found before, or struck by a person: kept as it is
            struck += not held.kept
            found += held.kept
            continue
        row = account_for(customer)
        rows[customer.customer_id] = row
        found += row.kept
        print(f"  {customer.customer_id:<24} {'press ' + row.links[0].url if row.kept else row.strike_reason}")
    accounts_path().write_text(TypeAdapter(list[Account]).dump_json(list(rows.values()), indent=2).decode() + "\n", encoding="utf-8")
    print(f"wrote {accounts_path().name}: {found} of {len(customers)} customers with a press page; {struck} struck by a person and left as they were")
    return 0
