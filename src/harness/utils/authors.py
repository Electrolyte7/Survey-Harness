from __future__ import annotations

import re


def dedupe_authors(authors: list[str]) -> list[str]:
    result: list[str] = []
    for author in authors:
        for clean in split_author_string(str(author)):
            if not clean or not any(char.isalpha() for char in clean):
                continue
            if any(_same_author(clean, existing) for existing in result):
                continue
            result = [existing for existing in result if not _same_author(existing, clean)]
            result.append(clean)
    return result


def split_author_string(value: str) -> list[str]:
    clean = _clean_author_text(value)
    if not clean:
        return []

    semicolon_parts = _split_nonempty(r";|；", clean)
    if len(semicolon_parts) > 1:
        return [_normalize_author_name(part) for part in semicolon_parts if _normalize_author_name(part)]

    and_parts = _split_nonempty(r"\s+and\s+", clean)
    if len(and_parts) > 1 and not any("," in part for part in and_parts):
        return [_normalize_author_name(part) for part in and_parts if _normalize_author_name(part)]

    comma_parts = _split_nonempty(r",|，", clean)
    if len(comma_parts) == 2:
        if _looks_like_inverted_pair(comma_parts[0], comma_parts[1]):
            return [_normalize_author_name(clean)]
        return [_normalize_author_name(part) for part in comma_parts if _normalize_author_name(part)]

    if len(comma_parts) > 2 and len(comma_parts) % 2 == 0:
        pairs = list(zip(comma_parts[::2], comma_parts[1::2], strict=False))
        if all(_looks_like_inverted_pair(last, first) for last, first in pairs):
            return [_normalize_author_name(f"{last}, {first}") for last, first in pairs]

    if len(comma_parts) > 1:
        return [_normalize_author_name(part) for part in comma_parts if _normalize_author_name(part)]

    return [_normalize_author_name(clean)]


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


def _clean_author_text(value: str) -> str:
    value = re.sub(r"\s+", " ", value).strip(" ,;")
    value = value.removeprefix("[").removesuffix("]").strip(" ,;")
    return value


def _normalize_author_name(value: str) -> str:
    clean = _clean_author_text(value)
    parts = _split_nonempty(r",|，", clean)
    if len(parts) == 2 and _looks_like_inverted_pair(parts[0], parts[1]):
        clean = f"{parts[1]} {parts[0]}"
    clean = re.sub(r"\s+", " ", clean).strip(" ,;")
    return clean


def _looks_like_inverted_pair(last: str, first: str) -> bool:
    last = _clean_author_text(last)
    first = _clean_author_text(first)
    if not last or not first:
        return False
    if "." in last:
        return False
    if not any(char.isalpha() for char in last + first):
        return False
    last_words = _wordish_parts(last)
    first_words = _wordish_parts(first)
    if not last_words or not first_words:
        return False
    if len(last_words) > 1 and len(first_words) > 1 and "." not in first:
        return False
    return len(last_words) <= 3 and len(first_words) <= 4


def _wordish_parts(value: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z.'-]*", value)


def _split_nonempty(pattern: str, value: str) -> list[str]:
    return [part.strip(" ,;") for part in re.split(pattern, value) if part.strip(" ,;")]
