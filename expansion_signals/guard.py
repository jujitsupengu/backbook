"""The one check that a quote is on its page, used for every quote the system stores."""

from __future__ import annotations

import re
from datetime import timedelta

from expansion_signals.schemas import SIGNAL_TIER, WINDOW_DAYS, ExtractedSignal, Item, Signal, signal_identity


def normalize(text: str | None) -> str:
    """Lower case, with every run of spaces or punctuation made one space, so typography cannot fail a match."""
    return " ".join(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())


def verify_quote(quote: str | None, page_text: str) -> bool:
    """The whole quote must be on the page, in order, so a real opening cannot carry an invented ending.

    Matching is on whole words: "us" is not on a page that only says "status".
    """
    words = normalize(quote)
    return bool(words) and f" {words} " in f" {normalize(page_text)} "


def judge_signal(proposed: ExtractedSignal, item: Item | None) -> str | None:
    """Why a proposed signal is dropped, or None when it stands.

    The quote is checked against the item's own text and nowhere else, so the model can only be right
    about a paragraph it was shown. Order: the item exists, the item is dated inside the window, then the
    quote. The answer's shape already limits the type to the signal list.
    """
    if item is None:
        return "item_not_in_pool"
    read_on = item.fetched_at.date()  # as the pool counts it, so a signal in the pool does not age out of the guard before the page is read again
    if not read_on - timedelta(days=WINDOW_DAYS) <= item.date_hint <= read_on:
        return "date_outside_window"
    if not verify_quote(proposed.quote, item.text):
        return "quote_not_in_item"
    return None


def to_signal(proposed: ExtractedSignal, item: Item, run_id: str) -> Signal:
    """A signal that passed judge_signal. The date, source and tier come from the item and the signal list, not the model."""
    return Signal(
        signal_id=signal_identity(item.account_id, item.item_id, proposed.signal_type.value),
        account_id=item.account_id,
        run_id=run_id,
        item_id=item.item_id,
        signal_type=proposed.signal_type,
        tier=SIGNAL_TIER[proposed.signal_type],
        quote=proposed.quote,
        quote_verified=True,
        signal_date=item.date_hint,
        source_url=item.source_url,
        reason=proposed.reason,
        confidence=proposed.confidence,
    )
