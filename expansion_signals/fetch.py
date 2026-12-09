"""Read allowed pages into a dated cache, so nothing is read twice.

  expansion-signals fetch              reads every kept merchant's pages and the coverage pages
  expansion-signals fetch --allowlist  prints the hosts the program may read, no network

A page that answered, or that a rule refuses, is cached and never read again; to re-read, delete data/cache. A timeout, a 429, a
5xx or an unreadable robots file is not cached, so running again retries only those pages. The raw
response is what is cached; text is cut from it on load, so changing the parser costs no fetch.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, date, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal

from expansion_signals.paths import data_dir
from expansion_signals.probe import ACCOUNTS, _dates_in
from expansion_signals.schemas import Account, Record, RobotsVerdict
from expansion_signals.urlguard import (
    REQUEST_HEADERS,
    TIMEOUT_SECONDS,
    _SafePageRedirects,
    crawl_delay_for,
    is_safe_url,
    public_opener,
    read_limited,
    robots_allows,
    robots_unreadable,
)
from expansion_signals.vendor import VENDOR

DATA = data_dir()
CACHE = DATA / "cache"
LOG = DATA / "fetch-log.jsonl"

COVERAGE_HOST = f"www.{VENDOR.domain}"  # config/vendor.json
COVERAGE_ACCOUNT = "coverage"
SITEMAP = f"https://{COVERAGE_HOST}/sitemap.xml"
COVERAGE_PAGE = re.compile(r"/(payment-methods(/[^/]+)?|products/[^/]+|solutions/[^/]+|technology/payouts)$")
# Newsroom items that could name a country the company acquires in; xref.py keeps only the sentences that do.
COVERAGE_NEWS = re.compile(r"/newsroom/[^/]*(acquir|charter|licen[cs]e|expand|launch|canad|japan|uae|australia|adopts-acp)[^/]*$")
ARTICLE_PATH = re.compile(r"/(news|newsroom|blog|source|press|latest-news)/")

MAX_BYTES = 10_000_000  # no page here is larger; stops a runaway download
MAX_ARTICLES = 30  # a press list shows newest first; the longest here links 28
DEFAULT_DELAY_SECONDS = 5.0  # when the robots file names no delay; Litware Exchange refused 20 of 26 articles at 1 second, 13 of those 20 at 5
MIN_SLUG_HYPHENS = 2  # deeper in a site, an article's last path part is a sentence; a section's is one or two words
BLOCK_RETRYABLE = (408, 425, 429)  # 4xx answers that mean "later"; every other 4xx is final

PageKind = Literal["press", "article", "customer_story", "careers", "coverage", "company"]
_VERSION = re.compile(r"^/((?:[a-z]{2}-[a-z]{2})|(?:[a-z]{2}/[a-z]{2}))(?:/|$)")
_LD_DATE = re.compile(r'"datePublished"\s*:\s*"(\d{4}-\d{2}-\d{2})')
_DATE_META = {"article:published_time", "datepublished", "date", "publish_date", "publishdate", "og:published_time"}


NEWS_KINDS = ("press", "article")  # a merchant with neither read has no data, whatever else was read


class Page(Record):
    """One saved page. `text` has one visible block per line and is cut from the saved response."""

    account_id: str
    kind: PageKind
    url: str
    final_url: str | None
    fetched_at: datetime
    status: int | None
    robots: RobotsVerdict
    error: str | None = None
    version: str | None = None
    published: date | None = None
    text: str = ""
    links: list[str] = []
    body: str = ""

    @property
    def readable(self) -> bool:
        return self.status == 200 and bool(self.body)


class FetchResult(Record):
    """Every page held for one account. `no_data` means no press page could be read: not the same as no signal."""

    account_id: str
    pages: list[Page]

    @property
    def no_data(self) -> bool:
        return not any(page.readable and page.kind in NEWS_KINDS for page in self.pages)


class _PageReader(HTMLParser):
    """Visible text one block per line, the links, and the date the page declares."""

    SKIP = {"title", "script", "style", "noscript", "template", "svg", "nav", "footer", "aside", "form", "button", "select"}
    BLOCK = {
        "p", "div", "li", "ul", "ol", "table", "tr", "td", "th", "section", "article", "main", "header",
        "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr", "blockquote", "figcaption", "dd", "dt", "time",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0
        self.links: list[str] = []
        self.declared: date | None = None

    def _declare(self, value: str | None) -> None:
        found = _dates_in(value or "")
        if found and self.declared is None:
            self.declared = found[0]

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "a" and fields.get("href"):
            self.links.append(fields["href"])
        elif tag == "meta":
            name = (fields.get("property") or fields.get("name") or fields.get("itemprop") or "").lower()
            if name in _DATE_META:
                self._declare(fields.get("content"))
        elif tag == "time" and not self._skip_depth:
            self._declare(fields.get("datetime"))
        if tag in self.SKIP:
            self._skip_depth += 1
        if tag in self.BLOCK:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
        if tag in self.BLOCK:
            self._parts.append("\n")

    def handle_data(self, data):
        if not self._skip_depth:
            self._parts.append(data)

    @property
    def text(self) -> str:
        lines = (" ".join(line.split()) for line in "".join(self._parts).split("\n"))
        return "\n".join(line for line in lines if line)


def read_html(markup: str) -> tuple[str, list[str], date | None]:
    """(visible text, links, declared date) with the built-in parser."""
    reader = _PageReader()
    reader.feed(markup)
    reader.close()
    declared = reader.declared
    if declared is None and (match := _LD_DATE.search(markup)):
        declared = next(iter(_dates_in(match[1])), None)
    return reader.text, reader.links, declared


def _is_markup(body: str) -> bool:
    head = body[:500].lstrip().lower()
    return not head.startswith(("<?xml", "<rss", "{", "["))


def _is_binary(body: str) -> bool:
    """A file served at a page's address (a PDF, an image, a zip) decodes as noise: it has no visible text to read."""
    head = body[:4000]
    return head.lstrip().startswith("%PDF") or head.count("\ufffd") > len(head) // 50


def _cache_path(url: str) -> Path:
    return CACHE / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}.json"


def _version(final_url: str | None) -> str | None:
    """Which language version answered, because some sites redirect by the reader's location."""
    match = _VERSION.match(urllib.parse.urlsplit(final_url or "").path)
    return match[1] if match else None


def _absolute(base: str, link: str) -> str | None:
    try:
        return urllib.parse.urljoin(base, link).split("#")[0].split("?")[0]
    except ValueError:  # a malformed link in someone's page is not worth stopping for
        return None


def _to_page(saved: dict) -> Page:
    fields = {**saved, "version": _version(saved.get("final_url"))}
    body = saved.get("body", "")
    if body and _is_markup(body) and not _is_binary(body):
        fields["text"], links, declared = read_html(body)
        base = saved.get("final_url") or saved["url"]
        fields["links"] = list(dict.fromkeys(url for link in links if (url := _absolute(base, link))))
        fields["published"] = declared
    return Page(**fields)


def allowed_hosts(accounts: list[Account]) -> set[str]:
    """The allowlist: the hosts of the kept merchants' listed pages, plus the company's own site."""
    urls = [link.url for a in accounts if a.kept for link in a.links + ([a.careers_feed] if a.careers_feed else [])]
    return {COVERAGE_HOST, *(urllib.parse.urlsplit(url).hostname for url in urls)}


class _AllowlistRedirects(_SafePageRedirects):
    """The safe opener's redirect rules, with the list checked first, so an off-list host is never contacted."""

    def __init__(self, hosts: set[str]) -> None:
        self.hosts = hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).hostname not in self.hosts:
            raise urllib.error.URLError(f"redirect to a host not on the allowlist: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Fetcher:
    timeout = TIMEOUT_SECONDS
    max_bytes = MAX_BYTES
    read_seconds: float | None = None  # the whole read's limit; the batch has only the per-read timeout

    def __init__(self, hosts: set[str]) -> None:
        self.hosts = hosts
        self.opener = public_opener(_AllowlistRedirects(hosts))
        self.new_fetches = 0

    def _read(self, account_id: str, kind: PageKind, url: str) -> dict:
        saved = {
            "account_id": account_id, "kind": kind, "url": url, "final_url": None,
            "fetched_at": datetime.now(UTC).isoformat(), "status": None, "robots": "allowed", "error": None, "body": "",
        }
        if urllib.parse.urlsplit(url).hostname not in self.hosts:
            return {**saved, "robots": "not_checked", "error": "host not on the allowlist"}
        if not is_safe_url(url):
            return {**saved, "robots": "not_checked", "error": "refused address, or no answer for its name"}
        if not robots_allows(url):
            return {**saved, "robots": "robots_unreadable" if robots_unreadable(url) else "disallowed"}
        self.new_fetches += 1
        request = urllib.request.Request(url, headers=REQUEST_HEADERS)
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                raw = read_limited(response, self.max_bytes + 1, self.read_seconds)
                charset = response.headers.get_content_charset() or "utf-8"
                saved.update(status=response.status, final_url=response.geturl(), body=raw[: self.max_bytes].decode(charset, "replace"))
        except urllib.error.HTTPError as exc:
            saved.update(status=exc.code, final_url=exc.geturl())
        except (OSError, ValueError, LookupError, http.client.HTTPException) as exc:
            saved.update(error=f"{type(exc).__name__}: {exc}"[:200])
        time.sleep(crawl_delay_for(url) or DEFAULT_DELAY_SECONDS)
        return saved

    def page(self, account_id: str, kind: PageKind, url: str) -> Page:
        """The saved page, read over the network only if no final answer is saved yet."""
        path = _cache_path(url)
        if path.exists():
            return _to_page(json.loads(path.read_text(encoding="utf-8")))
        saved = self._read(account_id, kind, url)
        status = saved["status"]
        refused_redirect = "redirect to a" in (saved["error"] or "")  # an off-list host or a robots rule: both are final
        final = refused_redirect or saved["robots"] == "disallowed" or status == 200 or (
            status is not None and 400 <= status < 500 and status not in BLOCK_RETRYABLE
        )
        if final:
            CACHE.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(saved), encoding="utf-8")
        _log(saved)
        return _to_page(saved)


def _log(saved: dict) -> None:
    final_url = saved["final_url"]
    row = {
        "fetched_at": saved["fetched_at"], "account_id": saved["account_id"], "kind": saved["kind"],
        "url": saved["url"], "host": urllib.parse.urlsplit(final_url or saved["url"]).hostname,
        "final_url": final_url, "version": _version(final_url), "status": saved["status"],
        "robots": saved["robots"], "bytes": len(saved["body"].encode()), "error": saved["error"],
    }
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as log:
        log.write(json.dumps(row) + "\n")


def article_links(press: Page, cap: int | None = MAX_ARTICLES, under_list: bool = False) -> list[str]:
    """Links on a press list that read as articles on the same host, in page order, capped.

    A link directly under the list is an article whatever its name ("/newsroom/fabrikam_market-pay"). Elsewhere
    on the path it needs a sentence-like name, which leaves out section pages ("/source/topics/ai/").
    under_list also takes any link below the list's own path, for a site whose press path is not one of the batch's words.
    """
    base = urllib.parse.urlsplit(press.final_url or press.url)
    host, list_path = base.hostname, base.path.rstrip("/")
    found = []
    for link in press.links:
        parts = urllib.parse.urlsplit(link)
        last = parts.path.rstrip("/").rsplit("/", 1)[-1]
        if (
            parts.hostname == host and link != press.final_url and not last.lower().endswith(".pdf")
            and last.count("-") + (parts.path.rstrip("/").rsplit("/", 1)[0] == list_path) * MIN_SLUG_HYPHENS >= MIN_SLUG_HYPHENS
            and (ARTICLE_PATH.search(parts.path) or (under_list and parts.path.startswith(f"{list_path}/")))
        ):
            found.append(link)
    return found[:cap]


def fetch(account: Account, fetcher: Fetcher) -> FetchResult:
    """Every page of one merchant: press list, its articles, customer story, job feed if it has one."""
    press_url, story_url = account.links[0].url, account.links[1].url
    press = fetcher.page(account.account_id, "press", press_url)
    pages = [press]
    links = article_links(press) or article_links(press, under_list=True)  # the wider rule, as sources chose the page by, when the narrow one finds none
    pages += [fetcher.page(account.account_id, "article", link) for link in links]
    pages.append(fetcher.page(account.account_id, "customer_story", story_url))
    if account.careers_feed:
        pages.append(fetcher.page(account.account_id, "careers", account.careers_feed.url))
    return FetchResult(account_id=account.account_id, pages=pages)


def coverage_urls(sitemap: Page) -> list[str]:
    urls = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", sitemap.body)
    return sorted({u for u in urls if COVERAGE_PAGE.search(u) or COVERAGE_NEWS.search(u)})


def fetch_coverage(fetcher: Fetcher) -> FetchResult:
    """The company's own pages listing markets, methods and products, found through its sitemap."""
    sitemap = fetcher.page(COVERAGE_ACCOUNT, "coverage", SITEMAP)
    pages = [fetcher.page(COVERAGE_ACCOUNT, "coverage", url) for url in coverage_urls(sitemap)]
    return FetchResult(account_id=COVERAGE_ACCOUNT, pages=pages)


def load_accounts() -> list[Account]:
    return [Account.model_validate(row) for row in json.loads(ACCOUNTS.read_text(encoding="utf-8"))]


def cached_merchants() -> list[FetchResult]:
    """What is saved for each kept merchant, with no network."""
    accounts = load_accounts()
    fetcher = _CacheOnly(allowed_hosts(accounts))
    return [fetch(a, fetcher) for a in accounts if a.kept]


def cached_coverage() -> FetchResult:
    """What is saved of the company's coverage pages, with no network."""
    return fetch_coverage(_CacheOnly(allowed_hosts(load_accounts())))


class _CacheOnly(Fetcher):
    def page(self, account_id: str, kind: PageKind, url: str) -> Page:
        path = _cache_path(url)
        if path.exists():
            return _to_page(json.loads(path.read_text(encoding="utf-8")))
        return Page(
            account_id=account_id, kind=kind, url=url, final_url=None, fetched_at=datetime.now(UTC),
            status=None, robots="not_checked", error="not in the cache",
        )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    accounts = load_accounts()
    hosts = allowed_hosts(accounts)
    if args == ["--allowlist"]:
        print("\n".join(sorted(hosts)))
        return 0
    if args:
        print("usage: expansion-signals fetch [--allowlist]", file=sys.stderr)
        return 2
    fetcher = Fetcher(hosts)
    print("account      pages readable failed  versions")
    for read in [*(lambda a=a: fetch(a, fetcher) for a in accounts if a.kept), lambda: fetch_coverage(fetcher)]:
        result = read()
        good = [page for page in result.pages if page.readable]
        versions = sorted({page.version for page in good if page.version})
        print(f"{result.account_id:<12} {len(result.pages):<5} {len(good):<8} {len(result.pages) - len(good):<7} {','.join(versions) or '-'}", flush=True)
    print(f"new fetches this run: {fetcher.new_fetches}")
    return 0
