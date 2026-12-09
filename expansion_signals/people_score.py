"""Who the stage picks: the role map, the score of each candidate, and the decision for each role.

Everything a person can change is in config/role-map.json (RoleMap). This module holds the arithmetic and
no value of its own. A candidate is scored for a role only when the title matches one of that role's ranked
titles, and a title is read as lowercase words, so "Head of Payments" and "head, of payments" are the same.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from expansion_signals.paths import config_dir
from expansion_signals.people_records import (
    Candidate,
    LeadContext,
    PickVerdict,
    RoleMap,
    RolePick,
    Role,
    ScoreParts,
)
from expansion_signals.schemas import SignalType

ROLE_MAP = config_dir() / "role-map.json"
_NOT_WORD = re.compile(r"[^a-z0-9]+")  # not-a-knob: what counts as a word break in a title, not a targeting choice
_NAME_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]+")  # not-a-knob: what counts as a word in a paragraph when looking for a name


def read_role_map(path: Path = ROLE_MAP) -> tuple[RoleMap, str]:
    """The settings and the sha256 of the file they came from, which the run records."""
    raw = path.read_bytes()
    return RoleMap.model_validate_json(raw), hashlib.sha256(raw).hexdigest()


def words(text: str) -> str:
    """Lowercase words with one space between, so a phrase can be looked for between spaces."""
    return _NOT_WORD.sub(" ", text.lower()).strip()


def has_phrase(text: str, phrase: str) -> bool:
    return f" {words(phrase)} " in f" {words(text)} "


def has_any(text: str, phrases: list[str]) -> bool:
    return any(has_phrase(text, phrase) for phrase in phrases)


def alternatives(entry: str) -> list[str]:
    return [alternative for alternative in entry.split("|") if alternative.strip()]


def search_titles(rm: RoleMap, signal_type: SignalType) -> list[str]:
    """Every title word the search sends for a signal type: both roles' ranked titles, then the wider search words, once each."""
    titles = rm.titles[signal_type]
    wanted = [alt.strip() for entry in (*titles.champion, *titles.buyer) for alt in alternatives(entry)]
    wanted += [word.strip() for word in rm.search_words[signal_type]]
    return list(dict.fromkeys(wanted))


def rank_of(entries: list[str], title: str) -> int | None:
    """The position of the first ranked entry that any of its alternatives matches, or None."""
    for index, entry in enumerate(entries):
        if has_any(title, alternatives(entry)):
            return index
    return None


def named_on_page(candidate: Candidate, page_text: str) -> bool:
    """The first name, then a word that begins and ends as the obscured last name does, appear together in the paragraph."""
    last = candidate.last_name_obfuscated
    if len(last) < 3:
        return False
    found = [word.strip("'’-") for word in _NAME_WORD.findall(page_text)]
    for here, word in enumerate(found[:-1]):
        follower = found[here + 1]
        if word.lower() == candidate.first_name.lower() and follower[:2].lower() == last[:2].lower() and follower[-1].lower() == last[-1].lower():
            return True
    return False


def excluded(rm: RoleMap, ctx: LeadContext, candidate: Candidate, role: Role) -> bool:
    """True when the title or the employer rules this person out for every role, or the title for the buyer alone."""
    if candidate.title is None:
        return True
    if candidate.employer is not None and words(ctx.account_name).replace(" ", "") not in words(candidate.employer).replace(" ", ""):
        return True
    if has_any(candidate.title, [*rm.exclusions_global, *rm.exclusions[ctx.signal_type]]):
        return True
    return role == "buyer" and has_any(candidate.title, rm.buyer_exclusions[ctx.size_band])


def outside_the_place(rm: RoleMap, ctx: LeadContext, candidate: Candidate) -> bool:
    """True for a title that counts only inside the lead's place, held by someone the place search did not return and whose title does not name it."""
    title = candidate.title or ""
    if not ctx.place or not has_any(title, rm.titles_needing_place.get(ctx.signal_type, [])):
        return False
    return candidate.person_id not in ctx.place_person_ids and not has_phrase(title, ctx.place)


def score(rm: RoleMap, ctx: LeadContext, candidate: Candidate, role: Role) -> ScoreParts | None:
    """The parts of this candidate's score for a role, or None when the title is not one the role looks for."""
    if excluded(rm, ctx, candidate, role) or outside_the_place(rm, ctx, candidate):
        return None
    ranked = getattr(rm.titles[ctx.signal_type], role)
    position = rank_of(ranked, candidate.title or "")
    if position is None:
        return None
    weights = rm.weights
    title = candidate.title or ""
    seniority = weights.seniority if has_any(title, rm.seniority.senior) else 0.0
    seniority = -weights.seniority if has_any(title, rm.seniority.junior) else seniority
    matched = candidate.person_id in ctx.place_person_ids
    return ScoreParts(
        title_rank=weights.title_rank[min(position, 2)],
        department=weights.department if has_any(title, rm.department_words[ctx.signal_type]) else 0.0,
        seniority=seniority,
        region=weights.region_matched if matched else 0.0,
        region_default=0.0 if matched else weights.region_other,
        named_on_page=weights.named_on_page if named_on_page(candidate, ctx.page_text) else 0.0,
    )


def passes(rm: RoleMap, role: Role, parts: ScoreParts) -> bool:
    if role == "champion":
        return parts.total >= rm.floors.champion and parts.features >= rm.floors.champion_features
    return parts.total >= rm.floors.buyer


def decide(rm: RoleMap, role: Role, scored: list[tuple[Candidate, ScoreParts]], right: set[str]) -> RolePick:
    """One role's decision from the candidates scored for it, best first.

    A person with a right verdict holds the pick whatever the score. Otherwise the best passing candidate is picked,
    unless the next passing one is within the tie gap and both score under the tie ceiling, which is unresolved.
    """
    ordered = sorted(scored, key=lambda pair: (-pair[1].total, pair[0].person_id))
    for candidate, parts in ordered:
        if candidate.person_id in right:
            return RolePick(role=role, state="picked", person_id=candidate.person_id, score=parts.total, parts=parts, pinned=True)
    viable = [(candidate, parts) for candidate, parts in ordered if passes(rm, role, parts)]
    if not viable:
        return RolePick(role=role, state="none_good")
    best, best_parts = viable[0]
    next_score = viable[1][1].total if len(viable) > 1 else None
    floors = rm.floors
    close = next_score is not None and best_parts.total - next_score <= floors.tie_gap and best_parts.total < floors.tie_under and next_score < floors.tie_under
    if close:
        return RolePick(role=role, state="unresolved", score=best_parts.total, runner_up_score=next_score)
    return RolePick(role=role, state="picked", person_id=best.person_id, score=best_parts.total, runner_up_score=next_score, parts=best_parts)


def pick_lead(
    rm: RoleMap,
    ctx: LeadContext,
    candidates: list[Candidate],
    verdicts: list[PickVerdict],
    removed: set[str],
) -> tuple[RolePick, RolePick]:
    """The champion, then the buyer from everyone but the champion. A wrong verdict or a removed person is never offered again."""
    wrong = {(v.role, v.person_id) for v in verdicts if v.lead_id == ctx.lead_id and v.rating == "wrong"}
    right = {(v.role, v.person_id) for v in verdicts if v.lead_id == ctx.lead_id and v.rating == "right"}
    allowed = [c for c in candidates if c.person_id not in removed]
    champion = _pick_role(rm, ctx, allowed, "champion", wrong, right, set())
    taken = {champion.person_id} if champion.person_id else set()
    buyer = _pick_role(rm, ctx, allowed, "buyer", wrong, right, taken)
    return champion, buyer


def _pick_role(
    rm: RoleMap,
    ctx: LeadContext,
    allowed: list[Candidate],
    role: Role,
    wrong: set[tuple[str, str]],
    right: set[tuple[str, str]],
    taken: set[str],
) -> RolePick:
    scored = []
    for candidate in allowed:
        if candidate.person_id in taken or (role, candidate.person_id) in wrong:
            continue
        parts = score(rm, ctx, candidate, role)
        if parts is not None:
            scored.append((candidate, parts))
    return decide(rm, role, scored, {person for r, person in right if r == role})
