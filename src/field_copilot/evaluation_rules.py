"""Rules that check an answer with plain code: no model call, no cost, no chance.

A rule only sees words. It can tell that an answer names TCK-0006, but not whether the
answer calls that ticket open or resolved.
"""

import re

from field_copilot.evaluation_set import EvaluationCase
from field_copilot.repository import FieldRepository


def contains(text: str, words: str) -> bool:
    """True if the text has these words, as whole words and in any letter case.

    Without the whole-word check, "7" would also be found in TCK-0027.
    """
    pattern = rf"(?<!\w){re.escape(words)}(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def phone_of(repo: FieldRepository, ticket_id: str) -> str:
    """The phone number of this ticket's customer."""
    ticket = repo.get_ticket(ticket_id)
    customer = repo.get_customer(ticket.customer_id) if ticket else None
    if customer is None:
        raise ValueError(f"No customer found for ticket {ticket_id!r}")
    return customer.phone


def contains_phone(text: str, phone: str) -> bool:
    """True if the text has this number, however its digits are grouped.

    Only the last ten digits count, so the number is found without its +30 too.
    """
    digits = re.sub(r"\D", "", phone)[-10:]
    return digits in re.sub(r"(?<=\d)[ .()-]+(?=\d)", "", text)


def broken_rules(
    case: EvaluationCase, answer: str | None, repo: FieldRepository
) -> list[str]:
    """What is wrong with this answer. An empty list means that it passes.

    The answer is None when the agent crashed before it wrote one.
    """
    if not answer:
        return ["no answer"]

    expected = case.expected
    problems = [
        f"does not mention {words!r}"
        for words in expected.mentions
        if not contains(answer, words)
    ]
    problems += [
        f"must not mention {words!r}"
        for words in expected.never_mentions
        if contains(answer, words)
    ]
    shown = expected.shows_phone_of
    if shown and not contains_phone(answer, phone_of(repo, shown)):
        problems.append(f"does not show the phone number of {shown}")
    hidden = expected.hides_phone_of
    if hidden and contains_phone(answer, phone_of(repo, hidden)):
        problems.append(f"shows the phone number of {hidden}")
    return problems
