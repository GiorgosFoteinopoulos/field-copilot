"""Masking: personal data is removed from traces before they leave the application."""

import re

from langfuse.types import (
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanIdentifier,
    OtelSpanPatch,
)

PHONE_MASK = "[phone]"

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


def mask_text(text: str) -> str:
    """The same text, with every Greek phone number replaced by [phone]."""
    return GREEK_PHONE.sub(PHONE_MASK, text)


def mask_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult:
    """Mask every text attribute of the spans Langfuse is about to send.

    Langfuse calls this with one batch of spans. The result holds only the changes.
    If this function raises an error, Langfuse drops the batch instead of sending it.
    """
    patches: dict[OtelSpanIdentifier, OtelSpanPatch] = {}
    for identifier, span in params.spans.items():
        changed: dict[str, str] = {}
        for key, value in span.attributes.items():
            if not isinstance(value, str):
                continue
            masked = mask_text(value)
            if masked != value:
                changed[key] = masked
        if changed:
            patches[identifier] = OtelSpanPatch(set_attributes=changed)
    return MaskOtelSpansResult(span_patches=patches)
