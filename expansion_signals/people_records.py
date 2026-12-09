"""Every record the people stage reads or writes. These are the only records that hold a person.

schemas.py stays free of person fields; a person lives in $EXPANSION_PEOPLE (people_store.py) and a
pick names one by person_id, which is a hash and says nothing about who it is. A people search gives a
first name, an obscured last name, a title and an employer, and this stage reads nothing else.
"""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import AwareDatetime, Field, model_validator

from expansion_signals.schemas import Record, Sha256, SignalType

Role = Literal["champion", "buyer"]
ROLES: tuple[Role, ...] = ("champion", "buyer")  # not-a-knob: the two roles, a closed set the Role type spells once
Route = Literal["search", "existing_contact"]
SizeBand = Literal["under_1k", "1k_10k", "over_10k"]
SearchSeniority = Literal["owner", "founder", "c_suite", "partner", "vp", "head", "director", "manager", "senior", "entry", "intern"]
LeadState = Literal["existing_contact", "vendor_failed", "empty", "none_good", "picked"]
RoleState = Literal["picked", "unresolved", "none_good"]
Rating = Literal["right", "wrong", "unsure"]
VerdictSource = Literal["person", "reply", "redirect"]

CEILING_TITLES = 30  # not-a-knob: the cap on what role-map.json may hold, enforced by RoleMap; a row of ranked titles or title words: the search sends them, and a longer list is a different question
CEILING_EXCLUSIONS = 50  # not-a-knob: the cap on what role-map.json may hold, enforced by RoleMap; exclusion and word lists
CEILING_SEARCH_WORDS = 50  # not-a-knob: the cap on what role-map.json may hold, enforced by RoleMap; the search's wider title words
CEILING_WEIGHT = 10.0  # not-a-knob: the cap on what role-map.json may hold, enforced by RoleMap; one feature worth more than the floor it is read against would decide a pick alone
CEILING_RESULTS = 100  # not-a-knob: the cap on what role-map.json may hold, enforced by RoleMap; Apollo's most per page


def make_person_id(vendor: str, vendor_id: str) -> str:
    """A person's id comes from the vendor and its id only, so no row is found by name, title or email."""
    return hashlib.sha256(f"{vendor}:{vendor_id}".encode()).hexdigest()[:16]


class SearchQuery(Record):
    """One search for one lead, built from the settings. Its hash decides whether a saved search still answers it."""

    lead_id: str
    domain: str = Field(min_length=3, description="The merchant's own web domain, typed by a person in the settings")
    titles: list[str] = Field(min_length=1, max_length=CEILING_TITLES + CEILING_SEARCH_WORDS)
    place: str | None = Field(default=None, description="The place the lead names, when the settings give one")
    limit: int = Field(ge=1, le=CEILING_RESULTS)
    seniorities: list[SearchSeniority] = Field(default=[], description="Seniority levels asked for; empty means no filter")


class Candidate(Record):
    """One person as a directory returned them. Nothing else about a person is read."""

    vendor: str = Field(min_length=1)
    vendor_id: str = Field(min_length=1)
    first_name: str = Field(min_length=1)
    last_name_obfuscated: str = Field(default="", description="As the vendor obscures it, such as Sm***h; empty when the vendor gave none")
    title: str | None = Field(default=None, description="None when the vendor has none; such a person cannot be scored")
    employer: str | None = None

    @property
    def person_id(self) -> str:
        return make_person_id(self.vendor, self.vendor_id)


class Person(Record):
    """A candidate that was read, as persons.json keeps them. The only place a name is written."""

    person_id: str
    vendor: str
    vendor_id: str
    first_name: str
    last_name_obfuscated: str
    title: str | None
    employer: str | None
    read_at: AwareDatetime

    @model_validator(mode="after")
    def _id_comes_from_the_vendor(self):
        if self.person_id != make_person_id(self.vendor, self.vendor_id):
            raise ValueError("person_id is derived from the vendor and its id")
        return self


class ScoreParts(Record):
    """Where a score came from, one number per feature. region_default is the part a candidate earns without evidence, and counts as no feature."""

    title_rank: float = Field(ge=0)
    department: float = Field(ge=0)
    seniority: float
    region: float = Field(ge=0)
    region_default: float = Field(ge=0)
    named_on_page: float = Field(ge=0)

    @property
    def total(self) -> float:
        return self.title_rank + self.department + self.seniority + self.region + self.region_default + self.named_on_page

    @property
    def features(self) -> int:
        return sum(part > 0 for part in (self.title_rank, self.department, self.seniority, self.region, self.named_on_page))


class RolePick(Record):
    """What the stage decided for one role on one lead. unresolved means two candidates were too close to call."""

    role: Role
    state: RoleState
    person_id: str | None = None
    score: float | None = None
    runner_up_score: float | None = None
    parts: ScoreParts | None = Field(default=None, description="The picked person's score parts; none when nobody was picked")
    pinned: bool = Field(default=False, description="True when a person's right verdict, not the score, holds this pick")

    @model_validator(mode="after")
    def _a_pick_names_a_person(self):
        if (self.state == "picked") != (self.person_id is not None):
            raise ValueError("a picked role names a person, and no other state does")
        if self.state == "picked" and (self.score is None or self.parts is None):
            raise ValueError("a pick carries its score and the parts it came from")
        if self.pinned and self.state != "picked":
            raise ValueError("only a picked role can be pinned")
        return self


class LeadPicks(Record):
    """One lead in exactly one state.

    existing_contact: the settings route this signal to a contact the account manager already has, so no search was made.
    vendor_failed: the directory gave no answer; this says nothing about the people.
    empty: the directory answered and found nobody.
    none_good: people were read and nobody passed. picked: at least one role has a person.
    """

    lead_id: str
    account_id: str
    signal_type: SignalType
    state: LeadState
    reason: str | None = Field(default=None, min_length=1)
    candidates_read: int = Field(default=0, ge=0)
    champion: RolePick | None = None
    buyer: RolePick | None = None

    @model_validator(mode="after")
    def _state_holds(self):
        roles = [pick for pick in (self.champion, self.buyer) if pick]
        if (self.champion and self.champion.role != "champion") or (self.buyer and self.buyer.role != "buyer"):
            raise ValueError("the champion slot holds the champion role and the buyer slot the buyer role")
        picked = [pick.person_id for pick in roles if pick.state == "picked"]
        if len(picked) != len(set(picked)):
            raise ValueError("one person does not fill both roles on a lead")
        if (self.state == "vendor_failed") != (self.reason is not None):
            raise ValueError("vendor_failed carries a reason, and no other state does")
        if self.state in ("existing_contact", "vendor_failed", "empty"):
            if roles or self.candidates_read:
                raise ValueError(f"{self.state} reads no candidates and picks no role")
        else:
            if self.candidates_read < 1 or len(roles) != 2:
                raise ValueError(f"{self.state} needs candidates read and a decision for both roles")
            if (self.state == "picked") != bool(picked):
                raise ValueError("picked means a role has a person, and none_good means no role has")
        return self


class PeopleRun(Record):
    """What one run of the stage read: the settings by hash, and whether every lead got an answer."""

    run_id: str
    started_at: AwareDatetime
    complete: bool = Field(description="False when any lead ended vendor_failed")
    role_map_sha256: Sha256 = Field(description="sha256 of config/role-map.json as the run read it")
    vendor: str
    leads_read: int = Field(ge=0)


class PicksFile(Record):
    """$EXPANSION_PEOPLE/picks.json: the run and one row per lead read."""

    run: PeopleRun
    leads: list[LeadPicks]

    @model_validator(mode="after")
    def _one_row_per_lead(self):
        ids = [lead.lead_id for lead in self.leads]
        if len(ids) != len(set(ids)) or len(ids) != self.run.leads_read:
            raise ValueError("one row per lead read, and the run counts them")
        if self.run.complete != all(lead.state != "vendor_failed" for lead in self.leads):
            raise ValueError("complete is false exactly when a lead has vendor_failed")
        return self


class PickVerdict(Record):
    """A person's judgment of one pick. Keyed by (lead_id, role, person_id); no name, no free text, so it outlives the person's row."""

    lead_id: str
    role: Role
    person_id: str
    rating: Rating
    source: VerdictSource = "person"
    decided_at: AwareDatetime
    role_map_sha256: Sha256 = Field(description="The settings the pick was made under")


class RoleTitles(Record):
    champion: list[str] = Field(max_length=CEILING_TITLES)
    buyer: list[str] = Field(max_length=CEILING_TITLES)


class Weights(Record):
    title_rank: list[float] = Field(min_length=3, max_length=3, description="Points for the first, second and any later title in a role's ranked list")
    department: float = Field(ge=0, le=CEILING_WEIGHT)
    seniority: float = Field(ge=0, le=CEILING_WEIGHT, description="Added for a senior title word, taken away for a junior one")
    region_matched: float = Field(ge=0, le=CEILING_WEIGHT, description="The search was filtered to the place the lead names")
    region_other: float = Field(ge=0, le=CEILING_WEIGHT, description="Everyone else")
    named_on_page: float = Field(ge=0, le=CEILING_WEIGHT)

    @model_validator(mode="after")
    def _ranks_within_ceiling(self):
        if any(not 0 <= rank <= CEILING_WEIGHT for rank in self.title_rank):
            raise ValueError(f"a title rank is worth 0 to {CEILING_WEIGHT:g}")
        return self


class Floors(Record):
    champion: float = Field(ge=0, le=CEILING_WEIGHT)
    champion_features: int = Field(ge=1, le=5, description="How many features the champion's score must come from")
    buyer: float = Field(ge=0, le=CEILING_WEIGHT)
    tie_gap: float = Field(ge=0, le=CEILING_WEIGHT)
    tie_under: float = Field(ge=0, le=CEILING_WEIGHT, description="Two passing candidates this close are unresolved only while both score under this")


class Seniority(Record):
    senior: list[str] = Field(max_length=CEILING_TITLES)
    junior: list[str] = Field(max_length=CEILING_TITLES)


class RoleMap(Record):
    """config/role-map.json: every value a person can change about who the stage picks. A run copies it by hash."""

    notes: str = Field(description="Where the hand-typed values came from")
    route: dict[SignalType, Route]
    titles: dict[SignalType, RoleTitles]
    exclusions_global: list[str] = Field(max_length=CEILING_EXCLUSIONS)
    exclusions: dict[SignalType, list[str]]
    weights: Weights
    floors: Floors
    search_words: dict[SignalType, list[str]]
    department_words: dict[SignalType, list[str]]
    seniority: Seniority
    results_per_search: int = Field(ge=1, le=CEILING_RESULTS)
    search_seniorities: list[SearchSeniority] = Field(description="Seniority levels the search asks for; empty means no filter")
    titles_needing_place: dict[SignalType, list[str]] = Field(description="Title words that count only for someone in the lead's place, or whose title names it")
    places: dict[str, str] = Field(description="lead_id to the place that lead names")
    size_band: dict[str, SizeBand] = Field(description="account_id to the merchant's size, typed by a person")
    buyer_exclusions: dict[SizeBand, list[str]]
    domains: dict[str, str] = Field(description="account_id to the merchant's own web domain")

    @model_validator(mode="after")
    def _every_signal_type_has_a_row(self):
        every = set(SignalType)
        for name in ("route", "titles", "exclusions", "search_words", "department_words"):
            if set(getattr(self, name)) != every:
                raise ValueError(f"{name} needs one row for each of the {len(every)} signal types")
        for rows in (*self.exclusions.values(), *self.buyer_exclusions.values(), *self.department_words.values()):
            if len(rows) > CEILING_EXCLUSIONS:
                raise ValueError(f"a list of words holds at most {CEILING_EXCLUSIONS}")
        if any(len(words) > CEILING_TITLES for words in self.titles_needing_place.values()):
            raise ValueError(f"titles_needing_place holds at most {CEILING_TITLES} a row")
        if any(len(words) > CEILING_SEARCH_WORDS for words in self.search_words.values()):
            raise ValueError(f"search_words holds at most {CEILING_SEARCH_WORDS} a row")
        return self


class SavedSearch(Record):
    """searches/<lead_id>.json: what one search returned, so a lead already searched is read from here before any new call."""

    lead_id: str
    query_sha256: Sha256 = Field(description="sha256 of the vendor name and the SearchQuery; a changed query is a new search")
    vendor: str
    read_at: AwareDatetime
    candidates: list[Candidate]
    place_person_ids: list[str] = Field(default=[], description="The candidates the place-filtered search also returned")


class LeadContext(Record):
    """What the scorer reads about one lead besides its candidates."""

    lead_id: str
    account_id: str
    account_name: str
    signal_type: SignalType
    size_band: SizeBand
    place: str | None = Field(default=None, description="The place the lead names, when the settings give one")
    page_text: str = Field(description="The paragraph the signal was found in")
    place_person_ids: list[str] = []
