"""Probe the candidate merchants for fetchability, never for signals.

Each page is reduced to numbers (status, bytes, visible characters, dated items in 180 days) and
its text is discarded inside the parser, so nobody can pick merchants for having signals.

  expansion-signals probe            probes every page in config/merchants.md, writes data/accounts.json
  expansion-signals probe --strikes  copies strike reasons from config/merchants.md, no network; checks the result
  expansion-signals probe --new      probes only the merchants not yet in data/accounts.json and appends them
"""

from __future__ import annotations

import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, date, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

from expansion_signals.paths import config_dir, data_dir, home
from expansion_signals.schemas import WINDOW_DAYS, Account, ProbeLink, RobotsVerdict
from expansion_signals.urlguard import (
    REQUEST_HEADERS,
    TIMEOUT_SECONDS,
    build_safe_opener,
    crawl_delay_for,
    is_safe_url,
    robots_allows,
    robots_unreadable,
)

MERCHANTS = config_dir() / "merchants.md"
ACCOUNTS = data_dir() / "accounts.json"

MIN_VISIBLE_CHARS = 500  # about four sentences; a script-only shell page shows less
MAX_BYTES = 10_000_000  # no newsroom page is larger; stops a runaway download
DEFAULT_DELAY_SECONDS = 1.0  # politeness when the robots file names no delay

COLUMNS = (
    "account_id", "name", "country", "us", "newsroom", "customer_story",
    "careers_feed", "products_in_use", "strike_reason",
)

_MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE_PATTERNS = (
    re.compile(r"\b(?P<y>20\d{2})-(?P<m>\d{2})-(?P<d>\d{2})(?!\d)"),
    re.compile(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<mon>{_MONTH}),?\s+(?P<y>20\d{{2}})\b", re.I),
    re.compile(rf"\b(?P<mon>{_MONTH})\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y>20\d{{2}})\b", re.I),
)
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


def _dates_in(text: str) -> list[date]:
    found = []
    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            parts = match.groupdict()
            month = _MONTHS.index(parts["mon"][:3].lower()) + 1 if parts.get("mon") else int(parts["m"])
            try:
                found.append(date(int(parts["y"]), month, int(parts["d"])))
            except ValueError:
                pass
    return found


class _PageStats(HTMLParser):
    """Keeps counts only. No page text survives this class."""

    SKIP = {"title", "script", "style", "noscript", "template", "svg"}

    def __init__(self, today: date) -> None:
        super().__init__(convert_charrefs=True)
        self.today = today
        self.visible_chars = 0
        self.dated_items = 0
        self._skip_depth = 0
        self._in_dated_time = False

    def _count(self, dates: list[date]) -> None:
        window_start = self.today - timedelta(days=WINDOW_DAYS)
        self.dated_items += sum(window_start <= d <= self.today for d in dates)

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag == "time" and not self._skip_depth:
            stamp = dict(attrs).get("datetime") or ""
            dates = _dates_in(stamp)
            if dates:  # the attribute is the date; do not count its display text again
                self._count(dates[:1])
                self._in_dated_time = True

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag == "time":
            self._in_dated_time = False

    def handle_data(self, data):
        if self._skip_depth:
            return
        self.visible_chars += len(" ".join(data.split()))
        if not self._in_dated_time:
            self._count(_dates_in(data))


def probe_page(url: str, opener: urllib.request.OpenerDirector, today: date) -> ProbeLink:
    now = datetime.now(UTC)
    def link(robots: RobotsVerdict, **fields) -> ProbeLink:
        return ProbeLink(url=url, robots=robots, probed_at=now, **fields)

    if not is_safe_url(url):
        return link("not_checked", error="refused address, or no answer for its name")
    if not robots_allows(url):
        return link("robots_unreadable" if robots_unreadable(url) else "disallowed")
    request = urllib.request.Request(url, headers=REQUEST_HEADERS)
    try:
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            body = response.read(MAX_BYTES + 1)
            status, charset = response.status, response.headers.get_content_charset() or "utf-8"
            final_url = response.geturl()
        text = body[:MAX_BYTES].decode(charset, "replace")
    except urllib.error.HTTPError as exc:
        return link("allowed", status=exc.code, final_url=exc.geturl())
    except (OSError, ValueError, LookupError, http.client.HTTPException) as exc:
        return link("allowed", error=f"{type(exc).__name__}: {exc}"[:200])
    stats = _PageStats(today)
    stats.feed(text)
    stats.close()
    return link(
        "allowed", final_url=final_url, status=status, bytes=len(body),
        visible_chars=stats.visible_chars, dated_items_180d=stats.dated_items,
    )


def read_merchants(path: Path = MERCHANTS) -> list[dict[str, str]]:
    """The one table in merchants.md, with '-' or an empty cell read as blank."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    table = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines if line.startswith("|")]
    header = [cell.strip("`").lower().replace(" ", "_") for cell in table[0]]
    if tuple(header) != COLUMNS:
        raise SystemExit(f"{path.name}: columns must be {COLUMNS}, found {tuple(header)}")
    return [
        {key: "" if cell == "-" else cell for key, cell in zip(header, row, strict=True)}
        for row in table[2:]
    ]


def to_account(row: dict[str, str], links: list[ProbeLink], careers: ProbeLink | None) -> Account:
    return Account(
        account_id=row["account_id"],
        name=row["name"],
        country=row["country"],
        is_us=row["us"].lower() in ("yes", "y", "true"),
        customer_story=row["customer_story"],
        links=links,
        careers_feed=careers,
        products_in_use=[p.strip() for p in row["products_in_use"].split(",") if p.strip()],
        kept=not row["strike_reason"],
        strike_reason=row["strike_reason"] or None,
    )


def check_accounts(accounts: list[Account], merchants: list[dict[str, str]]) -> list[str]:
    """Everything wrong with accounts.json against merchants.md, the list a person wrote; empty means done."""
    problems = []
    kept = [a for a in accounts if a.kept]
    want_kept = sum(1 for row in merchants if not row["strike_reason"])
    if len(accounts) != len(merchants):
        problems.append(f"{len(accounts)} rows, want {len(merchants)}: one per row of merchants.md")
    if len(kept) != want_kept:
        problems.append(f"{len(kept)} kept, want {want_kept}: the rows of merchants.md with no strike reason")
    for account in kept:
        good = [
            link for link in account.links
            if link.status == 200 and (link.visible_chars or 0) > MIN_VISIBLE_CHARS
        ]
        if len(good) < 2:
            problems.append(f"{account.account_id}: {len(good)} readable links, want 2")
    return problems


def _write(accounts: list[Account]) -> None:
    ACCOUNTS.parent.mkdir(parents=True, exist_ok=True)
    rows = ",\n".join(account.model_dump_json() for account in accounts)  # one account per line
    ACCOUNTS.write_text(f"[\n{rows}\n]\n", encoding="utf-8")


def _load_accounts() -> dict[str, Account]:
    rows = json.loads(ACCOUNTS.read_text(encoding="utf-8"))
    return {row["account_id"]: Account.model_validate(row) for row in rows}


def _apply_strikes() -> int:
    probed = _load_accounts()
    for row in read_merchants():
        have = probed.get(row["account_id"])
        want = [row["newsroom"], row["customer_story"], row["careers_feed"] or None]
        if not have or [link.url for link in have.links] + [have.careers_feed and have.careers_feed.url] != want:
            print(f"{row['account_id']}: its pages were never probed; run `expansion-signals probe`", file=sys.stderr)
            return 1
    accounts = [
        to_account(row, probed[row["account_id"]].links, probed[row["account_id"]].careers_feed)
        for row in read_merchants()
    ]
    _write(accounts)
    problems = check_accounts(accounts, read_merchants())
    print("\n".join(problems) if problems else f"ok: {len(accounts)} rows, {sum(a.kept for a in accounts)} kept")
    return 1 if problems else 0


def _probe_all(only_new: bool = False) -> int:
    known = _load_accounts() if only_new else {}
    opener = build_safe_opener()
    today = datetime.now(UTC).date()

    def polite(url: str) -> ProbeLink:
        result = probe_page(url, opener, today)
        time.sleep((crawl_delay_for(url) if result.robots == "allowed" else None) or DEFAULT_DELAY_SECONDS)
        return result

    accounts = list(known.values())
    print("account              us   status robots      bytes     visible dated  link")
    for row in read_merchants():
        if row["account_id"] in known:
            continue
        links = [polite(row["newsroom"]), polite(row["customer_story"])]
        careers = None
        if row["careers_feed"]:  # a job feed is JSON, so page counts would mean nothing here
            careers = polite(row["careers_feed"]).model_copy(update={"visible_chars": None, "dated_items_180d": None})
        accounts.append(to_account(row, links, careers))
        for link in links + ([careers] if careers else []):
            print(
                f"{row['account_id']:<20} {row['us'][:3]:<4} {link.status or '-':<6} {link.robots:<11}"
                f" {link.bytes or 0:<9} {link.visible_chars or 0:<7} {link.dated_items_180d or 0:<6}"
                f" {link.url}{'  ' + link.error if link.error else ''}"
            )
    _write(accounts)
    print(f"wrote {ACCOUNTS.relative_to(home()) if ACCOUNTS.is_relative_to(home()) else ACCOUNTS}: {len(accounts)} rows. Strike two in config/merchants.md, then run `expansion-signals probe --strikes`.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args == ["--strikes"]:
        return _apply_strikes()
    if args == ["--new"]:
        return _probe_all(only_new=True)
    if args:
        print("usage: expansion-signals probe [--strikes | --new]", file=sys.stderr)
        return 2
    return _probe_all()
