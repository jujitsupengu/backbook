"""Cut saved pages into the numbered item pool. No model is involved at any point.

  expansion-signals items         reads the cache, writes data/items.json, prints the counts per merchant
  expansion-signals items --more  fills the larger eval's new labels from the merchants added to the list; saved labels hold

A paragraph reaches the pool if it is over 40 characters, dated within 180 days, and hits a keyword
from the signal list. The keyword lists come from config/taxonomy.md and were committed before any
merchant article was read. Review changed them once: rival names became case-sensitive and a country
phrase must now be followed by a capitalised name, as the signal list says "a named country", because
"stripe" in fashion copy and "launches in beta" were filling slots. The pool is a prefilter: a signal in
a paragraph it cuts cannot be found by the model or labelled by the labeller, and the report says so.

Ranking inside a merchant, so the same cache always gives the same file: more signal types hit, then
a tier-one hit, then newer, then page order. At most 2 from one page while other pages have hits, so
one article cannot fill a merchant. A merchant's best job posting is taken first, because the job
feed is the only source of the hiring signal and press paragraphs would otherwise always outrank it.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from typing import NamedTuple
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from expansion_signals.fetch import DATA, FetchResult, Page, cached_merchants, read_html
from expansion_signals.labels import pool_record_path, pool_sha256, read_items, read_labels
from expansion_signals.probe import WINDOW_DAYS, _dates_in
from expansion_signals.schemas import (
    JOB_TYPES,
    SIGNAL_KEYWORDS,
    SIGNAL_TIER,
    Item,
    Record,
    SignalType,
)

ITEMS = DATA / "items.json"

MIN_CHARS = 40  # shorter than a sentence is noise
MAX_PER_ACCOUNT = 5  # 8 merchants x 5 = 40 items, at about 13 seconds each fits the 9 labelling minutes
MAX_PER_PAGE = 2
# The larger eval, 5 Nov 2026: the labeller labels 50 more, for breadth. Labels already saved on later Tailspin Rides and Proseware
# paragraphs are kept; the rest come from the merchants added to the list, evenly, up to the usual cap each.
MORE_LABELS = 50
HELD_OUT = DATA / "held-out.json"  # the new ids: no prompt is tuned on them, and the report scores them on their own
POOL_COUNTS = DATA / "pool-counts.json"
BOILERPLATE_PAGES = 3  # the same paragraph on this many of a merchant's pages is site furniture, not news
MAX_DATE_LINE_CHARS = 40  # a line this short holding a date is a date heading on a list page
# List pages are used only where articles cannot supply the text, and only where the layout was read:
# Adventure Foods links PDFs off the list and prints date, title, summary. Litware Exchange refuses many articles and
# prints title, author, date, summary, so the two lines above a date belong to the next date and are left out.
# Other list pages print dates in other places; their articles carry the same text with the right date.
LIST_PAGE_LINES_ABOVE_DATE: dict[str, int] = {}  # host: lines above a date that belong to the next entry, for a list page whose layout was read

KEYWORDS = SIGNAL_KEYWORDS  # from the signal list's Keywords section


class Candidate(NamedTuple):
    page_order: tuple[int, int]  # a feed holds many articles, and each entry counts as its own page
    line_order: int
    source_url: str
    fetched_at: object
    date_hint: date | None
    text: str
    is_job: bool


def _feed_paragraphs(page: Page, order: int) -> list[Candidate]:
    """An RSS feed: the article text sits in CDATA, so an XML parser reads it and each entry has its own date."""
    out = []
    for number, entry in enumerate(ET.fromstring(page.body.lstrip()).iter("item")):
        stamp = entry.findtext("pubDate")
        day = parsedate_to_datetime(stamp).date() if stamp else None
        html = entry.findtext("{http://purl.org/rss/1.0/modules/content/}encoded") or entry.findtext("description") or ""
        link = (entry.findtext("link") or page.url).split("?")[0]  # the feed tags its links with tracking fields
        lines = [entry.findtext("title") or "", *read_html(html)[0].splitlines()]
        out += [Candidate((order, number), n, link, page.fetched_at, day, line.strip(), False) for n, line in enumerate(lines)]
    return out


def _job_paragraphs(page: Page, order: int) -> list[Candidate]:
    """A job feed: one line per posting, dated by when it was first published, else last updated."""
    out = []
    for n, job in enumerate(json.loads(page.body).get("jobs", [])):
        found = _dates_in(job.get("first_published") or job.get("updated_at") or "")
        where = (job.get("location") or {}).get("name") or "location not given"
        text = f"Job posting: {job.get('title')}. Location: {where}."
        out.append(Candidate((order, 0), n, job.get("absolute_url") or page.url, page.fetched_at, found[0] if found else None, text, True))
    return out


def _html_paragraphs(page: Page, order: int) -> list[Candidate]:
    """An article takes its page's date. A list page has no one date, so a paragraph takes the date heading above it."""
    out, heading = [], None
    source = page.final_url or page.url
    lines = page.text.splitlines()
    dated_lines = {n: found[0] for n, line in enumerate(lines) if len(line) <= MAX_DATE_LINE_CHARS and (found := _dates_in(line))}
    lines_above = LIST_PAGE_LINES_ABOVE_DATE.get(urlsplit(source).hostname)
    if page.kind != "article" and lines_above is None:
        return []
    for n, line in enumerate(lines):
        if n in dated_lines:
            heading = dated_lines[n]
        elif page.kind == "article" or not any(n + gap in dated_lines for gap in range(1, (lines_above or 0) + 1)):
            day = page.published if page.kind == "article" else heading
            out.append(Candidate((order, 0), n, source, page.fetched_at, day, line, False))
    if page.kind == "article" and not page.published:  # no declared date: the first date heading in the text
        first = next((d for line in page.text.splitlines() if len(line) <= MAX_DATE_LINE_CHARS for d in _dates_in(line)), None)
        out = [c._replace(date_hint=first) for c in out]
    return out


def paragraphs(result: FetchResult, quiet: bool = False) -> list[Candidate]:
    out: list[Candidate] = []
    for order, page in enumerate(result.pages):
        if not page.readable or page.kind == "customer_story":
            continue
        reader = _job_paragraphs if page.kind == "careers" else _feed_paragraphs if not page.text and page.body.lstrip()[:5] in ("<?xml", "<rss ") else _html_paragraphs
        try:
            out += reader(page, order)
        except (ET.ParseError, ValueError, TypeError, AttributeError) as exc:  # one odd page must not stop the pool
            if not quiet:  # a try logs no link
                print(f"{result.account_id}: could not read {page.url}: {type(exc).__name__}", file=sys.stderr)
    return out


def _hits(candidate: Candidate) -> set[SignalType]:
    """A job line can only be the hiring signal; a press paragraph can be anything but."""
    if candidate.is_job:
        return {kind for kind in JOB_TYPES if KEYWORDS[kind].search(candidate.text)}
    return {kind for kind, pattern in KEYWORDS.items() if kind not in JOB_TYPES and pattern.search(candidate.text)}


def _rank(candidate: Candidate) -> tuple:
    hits = _hits(candidate)
    return (-len(hits), min(SIGNAL_TIER[k] for k in hits), -candidate.date_hint.toordinal(), candidate.page_order, candidate.line_order)


def pool(result: FetchResult, cap: int = MAX_PER_ACCOUNT, quiet: bool = False) -> tuple[list[Item], dict[str, int]]:
    """The items for one merchant, and how many paragraphs survived each step."""
    all_paragraphs = paragraphs(result, quiet)
    pages_holding: dict[str, set[tuple[int, int]]] = {}
    for c in all_paragraphs:
        pages_holding.setdefault(c.text, set()).add(c.page_order)
    seen, long_enough = set(), []
    for c in all_paragraphs:
        if len(c.text) > MIN_CHARS and c.text not in seen and len(pages_holding[c.text]) < BOILERPLATE_PAGES:
            seen.add(c.text)
            long_enough.append(c)
    dated = [
        c for c in long_enough
        if c.date_hint and c.fetched_at.date() - timedelta(days=WINDOW_DAYS) <= c.date_hint <= c.fetched_at.date()
    ]
    ranked = sorted((c for c in dated if _hits(c)), key=_rank)

    chosen = [c for c in ranked if c.is_job][:1]
    per_page: dict[tuple[int, int], int] = {c.page_order: 1 for c in chosen}
    for c in ranked:
        if len(chosen) < cap and c not in chosen and per_page.get(c.page_order, 0) < MAX_PER_PAGE:
            chosen.append(c)
            per_page[c.page_order] = per_page.get(c.page_order, 0) + 1
    chosen += [c for c in ranked if c not in chosen][: cap - len(chosen)]

    chosen.sort(key=lambda c: (c.page_order, c.line_order))
    items = [
        Item(
            account_id=result.account_id, item_id=f"{result.account_id}-{n:02d}", source_url=c.source_url,
            fetched_at=c.fetched_at, date_hint=c.date_hint, text=c.text,
        )
        for n, c in enumerate(chosen, start=1)
    ]
    counts = {
        "pages": sum(page.readable for page in result.pages if page.kind != "customer_story"),
        "paragraphs": len(long_enough), "dated": len(dated), "keyword": len(ranked), "pooled": len(items),
    }
    return items, counts


class PoolCounts(Record):
    """One merchant's paragraphs at each step of the cut. The report's funnel reads these."""

    account_id: str
    pages: int = Field(ge=0)
    paragraphs: int = Field(ge=0)
    dated: int = Field(ge=0)
    keyword: int = Field(ge=0)
    pooled: int = Field(ge=0)

    @model_validator(mode="after")
    def _each_step_narrows(self):
        if not self.paragraphs >= self.dated >= self.keyword >= self.pooled:
            raise ValueError("each step of the cut keeps at most what the step before it kept")
        return self


def _write_counts(rows: list[PoolCounts]) -> None:
    POOL_COUNTS.write_text(json.dumps([row.model_dump() for row in rows], indent=0) + "\n", encoding="utf-8")


def _write(rows: list[Item]) -> None:
    body = ",\n".join(item.model_dump_json() for item in rows)
    ITEMS.write_text(f"[\n{body}\n]\n", encoding="utf-8")


def _evenly(results: list[FetchResult], need: int) -> dict[str, list[Item]]:
    """Up to `need` items across merchants: each one's best first, one round at a time, so no merchant fills the pool."""
    taken: dict[str, list[Item]] = {result.account_id: [] for result in results}
    for cap in range(1, MAX_PER_ACCOUNT + 1):
        for result in results:
            if need <= 0:
                return taken
            now = pool(result, cap)[0]
            if len(now) > len(taken[result.account_id]):
                taken[result.account_id] = now
                need -= 1
    return taken


def add_more() -> int:
    """Keep every labelled item, drop the unlabelled later ones, and fill up to MORE_LABELS from the merchants with no item yet.

    Existing ids keep their text, so the labels on them still hold.
    """
    old = read_items()
    labelled = {label.item_id for label in read_labels()}
    kept = [item for item in old if item.item_id in labelled or int(item.item_id.rsplit("-", 1)[1]) <= MAX_PER_ACCOUNT]
    later = [item.item_id for item in kept if int(item.item_id.rsplit("-", 1)[1]) > MAX_PER_ACCOUNT]
    results = cached_merchants()
    missing = [result.account_id for result in results if result.no_data]
    if missing:
        print(f"no saved pages for {missing}: run expansion-signals fetch first", file=sys.stderr)
        return 1
    have = {item.account_id for item in kept}
    added = _evenly([result for result in results if result.account_id not in have], MORE_LABELS - len(later))
    rows = kept + [item for items in added.values() for item in items]
    counts_rows = []
    for result in results:
        _, counts = pool(result)
        pooled = sum(item.account_id == result.account_id for item in rows)
        counts_rows.append(PoolCounts(account_id=result.account_id, **{**counts, "pooled": pooled}))
        print(f"{result.account_id:<18} dated {counts['dated']:<5} keyword {counts['keyword']:<4} pooled {pooled}")
    _write(rows)
    pool_record_path().write_text(pool_sha256() + "\n", encoding="utf-8")
    new_ids = later + [item.item_id for items in added.values() for item in items]
    HELD_OUT.write_text(json.dumps(new_ids, indent=0) + "\n", encoding="utf-8")
    _write_counts(counts_rows)
    print(f"wrote {ITEMS.name}: {len(rows)} items, {len(new_ids)} held out, {len(new_ids) - len(later)} still to label")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args == ["--more"]:
        return add_more()
    if args:
        print("usage: expansion-signals items [--more]", file=sys.stderr)
        return 2
    if HELD_OUT.exists():
        print(f"{HELD_OUT.name} exists: re-cutting the pool would undo the larger eval's items", file=sys.stderr)
        return 1
    results = cached_merchants()
    if all(result.no_data for result in results):  # a clean checkout has no cache; never overwrite the pool with nothing
        print("no saved pages: run expansion-signals fetch first", file=sys.stderr)
        return 1
    rows, counts_rows, status = [], [], 0
    print("account      pages paragraphs dated keyword pooled")
    for result in results:
        items, counts = pool(result)
        rows += items
        counts_rows.append(PoolCounts(account_id=result.account_id, **counts))
        note = "  NO DATA: fetch failed" if result.no_data else ""
        print(f"{result.account_id:<12} {counts['pages']:<5} {counts['paragraphs']:<10} {counts['dated']:<5} {counts['keyword']:<7} {counts['pooled']}{note}")
        status |= result.no_data
    _write(rows)
    _write_counts(counts_rows)
    print(f"wrote {ITEMS.name}: {len(rows)} items")
    return 1 if status else 0
