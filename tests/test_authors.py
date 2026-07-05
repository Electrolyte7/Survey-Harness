from __future__ import annotations

from src.harness.utils.authors import dedupe_authors, split_author_string


def test_split_author_string_handles_inverted_semicolon_names() -> None:
    assert split_author_string("Zhao, Changyuan; Niyato, Dusit; Kim, Dong In") == [
        "Changyuan Zhao",
        "Dusit Niyato",
        "Dong In Kim",
    ]


def test_split_author_string_keeps_comma_separated_normal_names() -> None:
    assert split_author_string("Changyuan Zhao, Dusit Niyato") == [
        "Changyuan Zhao",
        "Dusit Niyato",
    ]


def test_dedupe_authors_matches_inverted_and_initial_variants() -> None:
    assert dedupe_authors(
        [
            "Zhao, Changyuan",
            "Changyuan Zhao",
            "Niyato, Dusit",
            "D. Niyato",
            "Dong In Kim",
            "Kim, Dong In",
        ]
    ) == ["Changyuan Zhao", "Dusit Niyato", "Dong In Kim"]
