from __future__ import annotations

import re


def dedupe_authors(authors: list[str]) -> list[str]:
    result: list[str] = []
    for author in authors:
        clean = re.sub(r"\s+", " ", str(author)).strip(" ,;")
        if not clean or not any(char.isalpha() for char in clean):
            continue
        if any(_same_author(clean, existing) for existing in result):
            continue
        result = [existing for existing in result if not _same_author(existing, clean)]
        result.append(clean)
    return result


def _same_author(left: str, right: str) -> bool:
    left_key = _author_key(left)
    right_key = _author_key(right)
    if left_key == right_key:
        return True
    left_parts = left_key.split()
    right_parts = right_key.split()
    if len(left_parts) < 2 or len(right_parts) < 2:
        return False
    if left_parts[-1] != right_parts[-1]:
        return False
    return _first_name_matches(left_parts[0], right_parts[0])


def _author_key(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z\s]", " ", value.casefold())).strip()


def _first_name_matches(left: str, right: str) -> bool:
    if left == right:
        return True
    if len(left) == 1 and right.startswith(left):
        return True
    if len(right) == 1 and left.startswith(right):
        return True
    return False
