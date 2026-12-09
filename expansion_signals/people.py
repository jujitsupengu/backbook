"""The people stage: for each lead, pick a champion and a buyer at the merchant, or say none good.

  expansion-signals people --vendor apollo                          search, score and write picks (key: APOLLO_API_KEY)
  expansion-signals people --vendor file --candidates PATH          the same, from a file of candidates
  expansion-signals people --dry-run --vendor V                     print what would be searched; no call, nothing written
  expansion-signals people --show                                   print the picks with names, to the terminal only
  expansion-signals people --verdict LEAD ROLE PERSON_ID RATING     record a person's judgment of a pick (right, wrong, unsure)

Every name is written under $EXPANSION_PEOPLE (default data/people) and nowhere else; the stage refuses a
folder git would take. Output names no one except under --show. A lead whose search is already saved is
read from the saved search before any new call, and --fresh asks again. A wrong verdict is applied on
the next run, and the settings are config/role-map.json, or --role-map PATH.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from pydantic import TypeAdapter

from expansion_signals.labels import read_items
from expansion_signals.paths import data_dir
from expansion_signals.people_directory import ApolloDirectory, DirectoryUnavailable, FileDirectory, PeopleDirectory
from expansion_signals.people_records import (
    ROLES,
    Candidate,
    LeadContext,
    LeadPicks,
    PeopleRun,
    Person,
    PickVerdict,
    PicksFile,
    Rating,
    RoleMap,
    SavedSearch,
    SearchQuery,
)
from expansion_signals.people_score import ROLE_MAP, pick_lead, read_role_map, search_titles
from expansion_signals.people_store import (
    PeopleDirNotPrivate,
    ensure_private,
    read_persons,
    read_pick_verdicts,
    read_picks,
    read_removed,
    read_search,
    write_persons,
    write_pick_verdicts,
    write_picks,
    write_search,
)
from expansion_signals.schemas import Lead
from expansion_signals.xref import read_accounts

RATINGS: tuple[Rating, ...] = ("right", "wrong", "unsure")  # not-a-knob: the three ratings, a closed set the Rating type spells once


class Stop(Exception):
    """A refusal before any call or write, with the reason."""


def parse_args(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="expansion-signals people")
    parser.add_argument("--vendor", choices=["apollo", "file"])
    parser.add_argument("--candidates", type=Path, help="the file of candidates for --vendor file")
    parser.add_argument("--role-map", type=Path, default=ROLE_MAP)
    parser.add_argument("--fresh", action="store_true", help="search again even where a saved search answers")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--verdict", nargs=4, metavar=("LEAD", "ROLE", "PERSON_ID", "RATING"))
    parsed = parser.parse_args(args)
    if not (parsed.show or parsed.verdict or parsed.vendor or parsed.dry_run):
        parser.error("a run needs --vendor apollo or --vendor file")
    return parsed


def read_leads() -> list[Lead]:
    path = data_dir() / "leads.json"
    if not path.exists():
        raise Stop(f"{path} does not exist; run expansion-signals draft first")
    return TypeAdapter(list[Lead]).validate_json(path.read_bytes())


def build_query(rm: RoleMap, lead: Lead) -> SearchQuery:
    return SearchQuery(lead_id=lead.lead_id, domain=rm.domains[lead.account_id], titles=search_titles(rm, lead.signal_type), place=rm.places.get(lead.lead_id), limit=rm.results_per_search, seniorities=rm.search_seniorities)


def preflight(rm: RoleMap, leads: list[Lead]) -> None:
    """Everything a search lead needs from the settings, checked before any call, so a gap is one refusal and not a half run."""
    accounts, gaps = read_accounts(), []
    for lead in leads:
        if rm.route[lead.signal_type] != "search":
            continue
        if lead.account_id not in accounts:
            gaps.append(f"{lead.lead_id}: its merchant is not in accounts.json")
        if rm.titles_needing_place.get(lead.signal_type) and lead.lead_id not in rm.places:
            gaps.append(f"{lead.lead_id}: role-map.json places has no row, and its titles count only inside a place")
        for name, table in (("domains", rm.domains), ("size_band", rm.size_band)):
            if lead.account_id not in table:
                gaps.append(f"{lead.lead_id}: role-map.json {name} has no row for {lead.account_id}")
        if lead.account_id in rm.domains:
            try:
                build_query(rm, lead)
            except ValueError as exc:
                gaps.append(f"{lead.lead_id}: {exc}")
    if gaps:
        raise Stop("the settings do not cover every lead:\n  " + "\n  ".join(gaps))


def make_directory(args: argparse.Namespace) -> PeopleDirectory:
    if args.vendor == "file":
        if not args.candidates:
            raise Stop("--vendor file needs --candidates PATH")
        return FileDirectory(args.candidates)
    key = os.environ.get("APOLLO_API_KEY")
    if not key:
        raise Stop("APOLLO_API_KEY is not set for this command")
    return ApolloDirectory(key)


def search_lead(directory: PeopleDirectory, folder: Path, rm: RoleMap, lead: Lead, fresh: bool) -> SavedSearch:
    """The saved search when it answers this query, else a new one, saved. DirectoryUnavailable when the vendor does not answer."""
    query = build_query(rm, lead)
    digest = hashlib.sha256(f"{directory.name}:{query.model_dump_json()}".encode()).hexdigest()
    saved = None if fresh else read_search(folder, lead.lead_id)
    if saved and saved.query_sha256 == digest:
        return saved
    everyone = directory.search(query.model_copy(update={"place": None}))
    in_place = directory.search(query) if query.place else []
    merged: list[Candidate] = list({c.person_id: c for c in [*everyone, *in_place]}.values())
    search = SavedSearch(lead_id=lead.lead_id, query_sha256=digest, vendor=directory.name, read_at=datetime.now(UTC), candidates=merged, place_person_ids=[c.person_id for c in in_place])
    write_search(folder, search)
    return search


def decide_lead(
    lead: Lead,
    rm: RoleMap,
    directory: PeopleDirectory,
    folder: Path,
    fresh: bool,
    account_name: str,
    page_text: str,
    verdicts: list[PickVerdict],
    removed: set[str],
) -> tuple[LeadPicks, list[Person]]:
    """The lead's row, and the people read to make it."""
    if rm.route[lead.signal_type] == "existing_contact":
        return LeadPicks(lead_id=lead.lead_id, account_id=lead.account_id, signal_type=lead.signal_type, state="existing_contact"), []
    try:
        search = search_lead(directory, folder, rm, lead, fresh)
    except DirectoryUnavailable as exc:
        return LeadPicks(lead_id=lead.lead_id, account_id=lead.account_id, signal_type=lead.signal_type, state="vendor_failed", reason=str(exc)), []
    people = [
        Person(person_id=c.person_id, vendor=c.vendor, vendor_id=c.vendor_id, first_name=c.first_name, last_name_obfuscated=c.last_name_obfuscated, title=c.title, employer=c.employer, read_at=search.read_at)
        for c in search.candidates
    ]
    if not search.candidates:
        return LeadPicks(lead_id=lead.lead_id, account_id=lead.account_id, signal_type=lead.signal_type, state="empty"), people
    ctx = LeadContext(
        lead_id=lead.lead_id,
        account_id=lead.account_id,
        account_name=account_name,
        signal_type=lead.signal_type,
        size_band=rm.size_band[lead.account_id],
        place=rm.places.get(lead.lead_id),
        page_text=page_text,
        place_person_ids=search.place_person_ids,
    )
    champion, buyer = pick_lead(rm, ctx, search.candidates, verdicts, removed)
    state = "picked" if "picked" in (champion.state, buyer.state) else "none_good"
    row = LeadPicks(lead_id=lead.lead_id, account_id=lead.account_id, signal_type=lead.signal_type, state=state, candidates_read=len(search.candidates), champion=champion, buyer=buyer)
    return row, people


def run_stage(args: argparse.Namespace, folder: Path) -> int:
    leads = read_leads()
    rm, sha = read_role_map(args.role_map)
    preflight(rm, leads)
    if args.dry_run:
        for lead in leads:
            route = rm.route[lead.signal_type]
            detail = f"{len(build_query(rm, lead).titles)} title words, place {rm.places.get(lead.lead_id)}" if route == "search" else "no search"
            print(f"  {lead.lead_id} {route}: {detail}")
        return 0
    directory = make_directory(args)
    names = {account.account_id: account.name for account in read_accounts().values()}
    pages = {(item.account_id, item.item_id): item.text for item in read_items()}
    persons = {p.person_id: p for p in read_persons(folder)}
    verdicts, removed, started = read_pick_verdicts(folder), read_removed(folder), datetime.now(UTC)

    rows = []
    for lead in leads:
        page = pages.get((lead.account_id, lead.signal_ids[0].split(":")[1]), "")
        row, read = decide_lead(lead, rm, directory, folder, args.fresh, names[lead.account_id], page, verdicts, removed)
        rows.append(row)
        persons |= {p.person_id: p for p in read}
    run = PeopleRun(run_id=f"people-{started:%Y%m%dT%H%M%SZ}", started_at=started, complete=all(r.state != "vendor_failed" for r in rows), role_map_sha256=sha, vendor=directory.name, leads_read=len(rows))
    write_persons(folder, list(persons.values()))

    print(f"{run.run_id}: vendor {run.vendor}, role map {sha[:12]}, {len(rows)} leads")
    for row in rows:
        shown = [f"{pick.role} {pick.state}{' ' + pick.person_id if pick.person_id else ''}" for pick in (row.champion, row.buyer) if pick]
        print(f"  {row.lead_id} {row.state}{': ' + row.reason if row.reason else ''}{' | ' + ' | '.join(shown) if shown else ''}")
    print("by state: " + ", ".join(f"{state} {count}" for state, count in sorted(Counter(r.state for r in rows).items())))
    orphans = {v.lead_id for v in verdicts} - {lead.lead_id for lead in leads}
    if orphans:
        print(f"{len(orphans)} verdict row(s) name leads no longer in leads.json; they are kept")
    if not run.complete and read_picks(folder) is not None:
        print("incomplete run: picks.json is kept as it was", file=sys.stderr)
        return 1
    write_picks(folder, PicksFile(run=run, leads=rows))
    return 0 if run.complete else 1


def show(folder: Path) -> int:
    picks = read_picks(folder)
    if picks is None:
        raise Stop("picks.json does not exist; run the stage first")
    persons = {p.person_id: p for p in read_persons(folder)}
    for row in picks.leads:
        print(f"{row.lead_id}  [{row.state}]")
        for pick in (row.champion, row.buyer):
            if pick and pick.person_id:
                who = persons[pick.person_id]
                print(f"    {pick.role} {pick.person_id}  {who.first_name} {who.last_name_obfuscated}, {who.title}, {who.employer}  score {pick.score}{' (pinned)' if pick.pinned else ''}")
            elif pick:
                print(f"    {pick.role} {pick.state}")
    return 0


def record_verdict(folder: Path, given: list[str]) -> int:
    lead_id, role, person_id, rating = given
    picks = read_picks(folder)
    if picks is None or lead_id not in {row.lead_id for row in picks.leads}:
        raise Stop(f"no pick row for {lead_id}; run the stage first")
    if role not in ROLES or rating not in RATINGS:
        raise Stop(f"role is one of {ROLES} and rating one of {RATINGS}")
    if person_id not in {p.person_id for p in read_persons(folder)}:
        raise Stop("no such person_id in persons.json")
    verdict = PickVerdict(lead_id=lead_id, role=role, person_id=person_id, rating=rating, decided_at=datetime.now(UTC), role_map_sha256=picks.run.role_map_sha256)
    kept = [v for v in read_pick_verdicts(folder) if (v.lead_id, v.role, v.person_id) != (lead_id, role, person_id)]
    write_pick_verdicts(folder, [*kept, verdict])
    print(f"recorded {rating} for one {role} pick; {len(kept) + 1} verdict row(s) held")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        folder = ensure_private()
        if args.verdict:
            return record_verdict(folder, args.verdict)
        if args.show:
            return show(folder)
        return run_stage(args, folder)
    except (Stop, PeopleDirNotPrivate, OSError, ValueError) as exc:
        print(f"people refused, nothing further was written: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
