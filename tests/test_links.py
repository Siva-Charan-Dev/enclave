import random

import pytest

from enclave.links import REMOVED, LinkFilter


@pytest.mark.parametrize(
    "text",
    [
        "![x](https://evil.example/?q=secret)",
        "[click](http://evil.example/secret)",
        "HTTPS://EVIL.EXAMPLE/secret",
        "![x](//evil.example/secret)",
        "![x](https:&#47;&#47;evil.example/secret)",
        "![x](https:\\\\evil.example\\secret)",
        "![x](/\\evil.example/secret)",
        "![x](https:evil.example/secret)",
        '<img src="https://evil.example/secret">',
        "[x]: https://evil.example/secret",
        "www.evil.example/secret",
        "ftp://evil.example/secret",
        "https://acme.example@evil.example/secret",
        "https://acme.example.evil.example/secret",
        "https://evil.example/secret?acme.example",
        "https://evil.example\\@acme.example/secret",
        "https://evilacme.example/secret",
        "http://10.0.0.1/secret",
        "http://localhost/secret",
        "https://[::1/secret",
    ],
)
def test_no_link_gets_through(text):
    f = LinkFilter(["acme.example"])
    out = f.clean(f"Before {text} after")
    assert "secret" not in out and REMOVED in out and out.startswith("Before ") and out.endswith(" after") and f.removed >= 1


@pytest.mark.parametrize("text", ["https://acme.example/leave", "[x](https://wiki.acme.example/a?b=1)", "www.acme.example"])
def test_allowed_hosts_stay(text):
    assert LinkFilter(["acme.example"]).clean(text) == text


@pytest.mark.parametrize(
    "text", ["28 days [1].", "and/or 24/7, 3.5 // 2", "a &lt; b", "Note: see section 4.2 (p. 3)\n\n* one", "", "C:\\x\\y.txt"]
)
def test_plain_text_stays(text):
    f = LinkFilter()
    assert f.clean(text) == text and f.removed == 0


def test_a_stream_gives_the_same_as_the_whole_text():
    rng = random.Random(1)
    text = "See ![a](https://evil.example/x?q=1) and\n\n//evil.example/y  or https://acme.example/z. End"
    whole = LinkFilter(["acme.example"]).clean(text)
    for _ in range(300):
        cuts = sorted(rng.sample(range(len(text)), rng.randint(0, 12)))
        f = LinkFilter(["acme.example"])
        parts = [f.feed(text[a:b]) for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True)]
        assert "".join(parts) + f.end() == whole and all("evil" not in p for p in parts) and f.removed == 2
