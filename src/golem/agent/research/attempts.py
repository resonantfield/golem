"""What the workers opened, stated by code.

A model can be told to admit that it never saw a picture and still describe it.
The functions here turn the records on each :class:`Finding` into text no model
writes: the lines under a finding in the supervisor's input, the section on
pictures below the sources, and the note above a report whose user named a page
that nobody could open.
"""

from collections.abc import Iterable, Sequence

from golem.agent.research.models import AttemptedAddress, Finding
from golem.tools.provenance import ATTACHMENT_PREFIX, is_attachment
from golem.urls import comparison_key, extract_urls, extract_user_urls, has_path, normalize_url

# The most addresses one list names before it only counts the rest.
_MAX_LISTED = 10


def _limited(addresses: Sequence[str]) -> list[str]:
    """Return the first addresses and, when there are more, how many more."""
    more = len(addresses) - _MAX_LISTED
    return [*addresses[:_MAX_LISTED], *([f"and {more} more"] if more > 0 else [])]


def _split_pictures(findings: Iterable[Finding]) -> tuple[list[str], list[str]]:
    """Return the pictures that were opened and those that never were.

    Args:
        findings: The findings to merge.

    Returns:
        Both lists in order of the first attempt, without duplicates. An address
        opened once, by any worker, is not in the second one.
    """
    records = [record for finding in findings for record in finding.pictures]
    seen = {
        normalize_url(address)
        for record in records
        if record.opened
        for address in _addresses(record)
    }
    opened: dict[str, str] = {}
    failed: dict[str, str] = {}
    for record in records:
        key = normalize_url(record.url)
        if record.opened:
            opened.setdefault(key, record.url)
        elif key not in seen:
            failed.setdefault(key, record.url)
    return list(opened.values()), list(failed.values())


def _addresses(record: AttemptedAddress) -> list[str]:
    """Return the requested address and, when it is known, the final one."""
    return [record.url, *([record.final_url] if record.final_url else [])]


def opened_addresses(findings: Iterable[Finding]) -> list[str]:
    """Return the web addresses the workers opened, for those of a later round.

    Args:
        findings: The findings of the rounds so far.

    Returns:
        The requested and the final address of every page and picture that was
        opened, without duplicates. An attached picture has no web address.
    """
    opened = [
        address
        for finding in findings
        for record in (*finding.pages, *finding.pictures)
        if record.opened
        for address in _addresses(record)
        if not is_attachment(address)
    ]
    return list(dict.fromkeys(opened))


def _in_words(address: str) -> str:
    """Return a picture's address as the user reads it in the report."""
    if not is_attachment(address):
        return address
    return f"your attached picture {address.removeprefix(ATTACHMENT_PREFIX)}"


def picture_lines(finding: Finding) -> list[str]:
    """Return the lines on a finding's pictures for the supervisor's input.

    Args:
        finding: The finding to describe.

    Returns:
        One line for the opened and one for the failed pictures, each only when
        there are any.
    """
    opened, failed = _split_pictures([finding])
    return [
        f"{label}: {'; '.join(_limited(addresses))}"
        for label, addresses in (
            ("Pictures opened", opened),
            ("Pictures that could not be opened", failed),
        )
        if addresses
    ]


def render_pictures_section(findings: Sequence[Finding]) -> str:
    """Render the report's section on the pictures the workers looked at.

    Args:
        findings: All findings of the run.

    Returns:
        The markdown section, or ``""`` when no worker tried to open a picture.
        The addresses are plain text, so no picture is embedded. An attached
        picture is named in words.
    """
    opened, failed = ([_in_words(a) for a in found] for found in _split_pictures(findings))
    if not opened and not failed:
        return ""
    listed = "\n".join(f"- {entry}" for entry in _limited(opened)) or "None."
    section = f"## Pictures Golem looked at\n{listed}"
    if failed:
        section += f"\n\nCould not be opened: {', '.join(_limited(failed))}"
    return section


def named_but_unopened(user_text: str, findings: Iterable[Finding]) -> list[str]:
    """Return the addresses the user named that no worker opened.

    Addresses are compared without the scheme, a leading ``www.`` and a trailing
    slash, and both the requested and the final address of an attempt count.

    Args:
        user_text: What the user wrote.
        findings: All findings of the run.

    Returns:
        The addresses in the form :func:`~golem.urls.extract_user_urls` gives
        them, without duplicates. A bare name such as ``Node.js`` looks like an
        address, so one without scheme and path is returned only when a worker
        tried to open it.
    """
    tried: set[str] = set()
    opened: set[str] = set()
    for finding in findings:
        for record in (*finding.pages, *finding.pictures):
            keys = {comparison_key(address) for address in _addresses(record)}
            tried |= keys
            if record.opened:
                opened |= keys
    explicit = set(extract_urls(user_text))
    unopened: dict[str, str] = {}
    for address in extract_user_urls(user_text):
        key = comparison_key(address)
        certain = address in explicit or has_path(address) or key in tried
        if certain and key not in opened:
            unopened.setdefault(key, address)
    return list(unopened.values())


def render_unopened_note(addresses: Sequence[str]) -> str:
    """Render the note that goes above a report, or ``""`` without addresses."""
    if not addresses:
        return ""
    return (
        f"> **Note:** Golem could not open {', '.join(addresses)}, "
        "which you named in your question."
    )
