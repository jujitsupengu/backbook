"""The people directory: one question asked of a vendor, and the one way it can fail.

The stage asks a PeopleDirectory for candidates and never learns which vendor answered. Two adapters sit
below the port: Apollo's people search (credit-free; it returns a first name, an obscured last name, a
title and an employer, and nothing else), and a file of candidates for tests and for a hand-made fallback.
The Apollo key comes from the caller and is sent in a header; it is in no message, file or log line.
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Protocol

from pydantic import Field, TypeAdapter

from expansion_signals.people_records import Candidate, SearchQuery
from expansion_signals.schemas import Record

APOLLO_SEARCH_URL = "https://api.apollo.io/api/v1/mixed_people/api_search"  # not-a-knob: the vendor's address
TIMEOUT_SECONDS = 30  # not-a-knob: one page of ten to fifty people; a search that takes longer is treated as unreachable
APOLLO_REFUSALS = {  # not-a-knob: the vendor's status codes and what each one means
    401: "apollo refused the key (401)",
    403: "apollo does not let this key or plan search people (403)",
    422: "apollo refused the search parameters (422)",
    429: "apollo's rate limit was reached (429)",
}


class DirectoryUnavailable(Exception):
    """The vendor gave no usable answer to this search. The lead ends vendor_failed with this reason, never none_good."""


class PeopleDirectory(Protocol):
    name: str

    def search(self, query: SearchQuery) -> list[Candidate]:
        """Candidates for one lead. An empty list means the vendor answered and found nobody; DirectoryUnavailable means it did not answer."""
        ...


class FileRow(Record):
    vendor_id: str
    first_name: str
    last_name_obfuscated: str = ""
    title: str | None = None
    employer: str | None = None
    in_place: bool = Field(default=False, description="Returned by a search filtered to the lead's place")


class FileDirectory:
    """Candidates read from a JSON file keyed by lead_id. A missing or unreadable file is the vendor being unavailable."""

    name = "file"

    def __init__(self, path: Path):
        self.path = path

    def search(self, query: SearchQuery) -> list[Candidate]:
        try:
            rows = TypeAdapter(dict[str, list[FileRow]]).validate_json(self.path.read_bytes())
        except (OSError, ValueError) as exc:
            raise DirectoryUnavailable(f"candidates file {self.path.name} cannot be read: {type(exc).__name__}") from None
        return [
            Candidate(vendor=self.name, vendor_id=row.vendor_id, first_name=row.first_name, last_name_obfuscated=row.last_name_obfuscated, title=row.title, employer=row.employer)
            for row in rows.get(query.lead_id, [])
            if row.in_place or not query.place
        ]


def apollo_query_string(query: SearchQuery) -> str:
    """Apollo's search takes every parameter in the query string; an array repeats its key."""
    params = [("per_page", str(query.limit)), ("page", "1"), ("include_similar_titles", "true"), ("q_organization_domains_list[]", query.domain)]
    params += [("person_titles[]", title) for title in query.titles]
    params += [("person_locations[]", query.place)] if query.place else []
    params += [("person_seniorities[]", level) for level in query.seniorities]
    return urllib.parse.urlencode(params)


def apollo_reason(refusal: urllib.error.HTTPError) -> str:
    """Apollo's own words for a 403 (such as a plan that lacks the API), cut short; the key is never in them."""
    try:
        return str(json.loads(refusal.read())["error"])[:160]
    except (ValueError, KeyError, TypeError, OSError):
        return "no reason given"


def parse_apollo(body: bytes) -> list[Candidate]:
    """The people in an Apollo answer. Anything that is not a list of people is the vendor not answering."""
    try:
        people = json.loads(body)["people"]
        found = []
        for row in people:
            if not row.get("id") or not row.get("first_name"):
                continue
            organization = row.get("organization") or {}
            found.append(
                Candidate(
                    vendor="apollo",
                    vendor_id=str(row["id"]),
                    first_name=str(row["first_name"]),
                    last_name_obfuscated=str(row.get("last_name_obfuscated") or ""),
                    title=row.get("title") or None,
                    employer=organization.get("name") or None,
                )
            )
        return found
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise DirectoryUnavailable(f"apollo answered something that is not a list of people: {type(exc).__name__}") from None


class ApolloDirectory:
    name = "apollo"

    def __init__(self, api_key: str):
        self._api_key = api_key

    def search(self, query: SearchQuery) -> list[Candidate]:
        request = urllib.request.Request(
            f"{APOLLO_SEARCH_URL}?{apollo_query_string(query)}",
            data=b"",
            method="POST",
            headers={"x-api-key": self._api_key, "Accept": "application/json", "Content-Type": "application/json", "Cache-Control": "no-cache"},
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            reason = APOLLO_REFUSALS.get(exc.code, f"apollo answered HTTP {exc.code}")
            raise DirectoryUnavailable(f"{reason}: {apollo_reason(exc)}" if exc.code == 403 else reason) from None
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise DirectoryUnavailable(f"apollo could not be reached: {type(exc).__name__}") from None
        return parse_apollo(body)
