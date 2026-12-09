"""Reading one company's own site: its home page, its sitemap, and the pages on it whose paths match a pattern.

Every request goes through fetch.Fetcher, so robots rules, the address guard, the host allowlist, the politeness
delay, the cache and the fetch log all apply. Nothing here reads a host other than the domain and its www name.
"""

from __future__ import annotations

import re
import urllib.parse

from pydantic import TypeAdapter

from expansion_signals.fetch import Fetcher, Page, PageKind
from expansion_signals.schemas import Domain

MAX_SITEMAP_URLS = 5000  # a sitemap past this is read only this far; the pages wanted are near the top of a site's own paths


def as_domain(text: str | None) -> str | None:
    """A plain domain from what a page or a model wrote ("https://www.example.com/" gives "example.com"); None when it is not one."""
    bare = (text or "").strip().lower().removeprefix("https://").removeprefix("http://").removeprefix("www.").strip("/")
    try:
        return TypeAdapter(Domain).validate_python(bare) if bare else None
    except ValueError:
        return None


def hosts_for(domain: str) -> set[str]:
    bare = domain.removeprefix("www.")
    return {bare, f"www.{bare}"}


def fetcher_for(domain: str) -> Fetcher:
    return Fetcher(hosts_for(domain))


def home_page(fetcher: Fetcher, account_id: str, kind: PageKind, domain: str) -> Page:
    """The www page if it reads, else the bare domain's."""
    bare = domain.removeprefix("www.")
    first = fetcher.page(account_id, kind, f"https://www.{bare}/")
    return first if first.readable else fetcher.page(account_id, kind, f"https://{bare}/")


def sitemap_urls(fetcher: Fetcher, account_id: str, home: Page) -> list[str]:
    """The <loc> entries of the site's sitemap, and of the sitemaps it indexes, one level down."""
    root = urllib.parse.urlsplit(home.final_url or home.url)
    top = fetcher.page(account_id, "company", f"{root.scheme}://{root.hostname}/sitemap.xml")
    locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", top.body)
    locale = locale_of(home.final_url or home.url)
    nested = sorted((loc for loc in locs if loc.endswith(".xml")), key=lambda loc: (locale is None or locale not in loc.lower(), loc))[:10]
    urls = [loc for loc in locs if not loc.endswith(".xml")]
    for index in nested:
        urls += re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", fetcher.page(account_id, "company", index).body)
    return urls[:MAX_SITEMAP_URLS]


def same_site_links(page: Page, domain: str) -> list[str]:
    """Absolute links on the page that stay on the company's own hosts, in page order, once each."""
    base, hosts, seen = page.final_url or page.url, hosts_for(domain), []
    for link in page.links:
        url = urllib.parse.urljoin(base, link).split("#", 1)[0]
        if urllib.parse.urlsplit(url).hostname in hosts and url not in seen:
            seen.append(url)
    return seen


LOCALE = re.compile(r"^/([a-z]{2}(?:[-_][a-z]{2})?)(?=/|$)", re.IGNORECASE)
LISTING = re.compile(r"/(authors?|tags?|category|categories|archive|search[\w-]*|page/\d+)(/|$)")  # index pages of a blog, which name no one


def locale_of(url: str) -> str | None:
    match = LOCALE.match(urllib.parse.urlsplit(url).path)
    return match[1].lower() if match else None


def pick(urls: list[str], pattern: re.Pattern[str], cap: int, locale: str | None = None) -> list[str]:
    """Up to `cap` URLs whose path matches, in the home page's language, shortest path first: a section's index before its deep pages."""
    matched = {
        url for url in urls
        if pattern.search(path := urllib.parse.urlsplit(url).path.lower()) and not LISTING.search(path) and locale_of(url) in (locale, None)
    }
    return sorted(matched, key=lambda url: (len(urllib.parse.urlsplit(url).path), url))[:cap]
