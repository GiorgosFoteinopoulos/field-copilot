"""Masking: personal data is removed from traces before they leave the application."""

import re
from collections.abc import Iterable

from langfuse.types import (
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanIdentifier,
    OtelSpanPatch,
)

from field_copilot.models import Customer

PHONE_MASK = "[phone]"
NAME_MASK = "[name]"
ADDRESS_MASK = "[address]"

GREEK_PHONE = re.compile(
    r"""
    (?: (?<![\w.-]) | (?<=\\[nrt]) )   # not in the middle of a longer word or number
    (?: (?:\+|00) 30 [ .-]? )?         # +30 or 0030, if it is there
    (?: 2[1-8] | 69 )                  # a landline starts with 21 to 28, a mobile with 69
    (?: [ .-]? \d ){8}                 # eight more digits, with or without separators
    (?! [\w-] )                        # and then the number ends
    """,
    re.VERBOSE,
)


def find_any(values: Iterable[str]) -> re.Pattern[str] | None:
    """A pattern that finds any of these texts, or None when there are none."""
    longest_first = sorted({v for v in values if v}, key=len, reverse=True)
    if not longest_first:
        return None
    choices = "|".join(re.escape(value) for value in longest_first)
    return re.compile(rf"(?:{choices})(?!\w)", re.IGNORECASE)


class Masker:
    """Replaces phone numbers, and the names and addresses of known customers."""

    def __init__(self, customers: Iterable[Customer]) -> None:
        names: list[str] = []
        addresses: list[str] = []
        for customer in customers:
            names.append(customer.name)
            addresses.append(customer.address)
            street, _, _ = customer.address.partition(",")
            addresses.append(street)
        self._names = find_any(names)
        self._addresses = find_any(addresses)

    def mask_text(self, text: str) -> str:
        """The same text, without personal data."""
        text = GREEK_PHONE.sub(PHONE_MASK, text)
        if self._addresses is not None:
            text = self._addresses.sub(ADDRESS_MASK, text)
        if self._names is not None:
            text = self._names.sub(NAME_MASK, text)
        return text

    def mask_spans(self, *, params: MaskOtelSpansParams) -> MaskOtelSpansResult:
        """Mask every text attribute of the spans Langfuse is about to send.

        Langfuse calls this with one batch of spans. The result holds only the
        changes. If this method raises an error, Langfuse drops the batch instead
        of sending it.
        """
        patches: dict[OtelSpanIdentifier, OtelSpanPatch] = {}
        for identifier, span in params.spans.items():
            changed: dict[str, str] = {}
            for key, value in span.attributes.items():
                if not isinstance(value, str):
                    continue
                masked = self.mask_text(value)
                if masked != value:
                    changed[key] = masked
            if changed:
                patches[identifier] = OtelSpanPatch(set_attributes=changed)
        return MaskOtelSpansResult(span_patches=patches)
