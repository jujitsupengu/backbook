"""Holds claim 2 of the Apollo contract: an answer that is not a list of people is the vendor not answering, never an empty search."""

from __future__ import annotations

import pytest

from expansion_signals.people_directory import DirectoryUnavailable, parse_apollo


@pytest.mark.parametrize("answer", [b"<html>gateway timeout</html>", b'{"error": "rate limited"}', b'{"people": null}'])
def test_an_answer_that_is_not_people_is_the_vendor_not_answering(answer):
    with pytest.raises(DirectoryUnavailable):
        parse_apollo(answer)
