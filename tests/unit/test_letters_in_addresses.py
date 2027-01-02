"""Section 8 of the keep-thinking spec: web addresses with letters such as umlauts."""

import pytest

from golem.tools import provenance
from golem.tools.provenance import SourceOrigin
from golem.tools.view_image import ViewImageArgs
from golem.urls import extract_user_urls, normalize_url

TYPED = "https://de.wikipedia.org/wiki/Köln"
ENCODED = "https://de.wikipedia.org/wiki/K%C3%B6ln"


@pytest.mark.parametrize(
    ("one", "other"),
    [
        (TYPED, ENCODED),
        (TYPED, "https://de.wikipedia.org/wiki/K%c3%b6ln"),
        ("https://a.test/?q=Köln", "https://a.test/?q=K%c3%b6ln"),
        ("https://a.test/東京/", "https://a.test/%E6%9D%B1%E4%BA%AC"),
        ("https://münchen.test/a", "https://xn--mnchen-3ya.test/a"),
        ("https://MÜNCHEN.test:8443/a", "https://xn--mnchen-3ya.test:8443/a"),
        # As the tools receive it: pydantic keeps the sharp s.
        ("https://straße.test/", "https://xn--strae-oqa.test/"),
    ],
)
def test_two_forms_of_one_address_are_equal(one: str, other: str) -> None:
    assert normalize_url(one) == normalize_url(other)


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("https://a.test/K%C3%B6ln", "https://a.test/Koln"),
        ("https://a.test/a%2Fb", "https://a.test/a/b"),
        ("https://a.test/?q=%FE", "https://a.test/?q=%FF"),
    ],
)
def test_different_addresses_stay_different(one: str, other: str) -> None:
    assert normalize_url(one) != normalize_url(other)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://a.test/100%/x", "https://a.test/100%/x"),
        ("https://a.test/%zz%c3%", "https://a.test/%zz%C3%"),
        ("https://a.test/a%2fb", "https://a.test/a%2Fb"),
        ("https://a.test/%c3%b6ö", "https://a.test/%C3%B6%C3%B6"),
        ("https://a.test/%ff", "https://a.test/%FF"),
    ],
)
def test_existing_and_broken_codes_are_left_alone(url: str, expected: str) -> None:
    assert normalize_url(url) == expected


def test_a_host_that_cannot_be_converted_is_compared_as_it_is() -> None:
    host = "ö|x.test"  # "|" is not allowed in a host name
    assert normalize_url(f"https://{host}/a") == f"https://{host}/a"


@pytest.mark.parametrize(
    "url", ["https://a.test/\ud800", "https://a.test/?q=\ud800", "https://ö\ud800/"]
)
def test_a_broken_character_does_not_raise(url: str) -> None:
    normalize_url(url)


def test_a_typed_address_can_be_opened_in_the_form_the_tools_get() -> None:
    [typed] = extract_user_urls(f"Read {TYPED} please")
    assert typed == TYPED  # shown as given
    token = provenance.activate([typed, "https://münchen.test/ä.png"])
    try:
        for address in (TYPED, ENCODED, "https://münchen.test/ä.png"):
            received = str(ViewImageArgs.model_validate({"url": address}).url)
            assert provenance.classify(received) is SourceOrigin.USER
    finally:
        provenance.deactivate(token)
