# Copyright 2026 Observational Health Data Sciences and Informatics
#
# Adapted and modified from OHDSI/Circepy (circe/sqlrender/{tokenizer,translator,bigquery_spark}.py,
# Copyright 2025 OHDSI Community, Apache License 2.0), which is itself derived from
# OHDSI/SqlRender (Copyright Observational Health Data Sciences and Informatics,
# Apache License 2.0). Modifications add compiled-regex ASCII tokenization, LRU-cached
# dialect rule tables, vocabulary-filtered streaming per-statement search, and batched
# single-pass replacement with exact sequential tail resume.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Accelerated SqlRender dialect translator compatible with ``ohdsi-circepy``.

``ohdsi-circepy`` 0.3.0's pure-Python ``circe.sqlrender.translate`` re-tokenizes the
entire SQL script character-by-character on every replacement pattern and every match
(O(P * L + M * L)). On complex Circe cohorts (30-60 KB SQL), translation alone takes
1-2.5 seconds per cohort - often longer than DuckDB takes to execute the cohort SQL on
billions of rows.

This module implements a drop-in, byte-for-byte equivalent translator using
``ohdsi-circepy``'s own ``replacementPatterns.csv`` patterns (mirroring ``ohdsi-circepy``
0.3.0 semantics) with:

1. Compiled-regex ASCII SQL tokenization with ``slots=True`` tokens and exact Unicode
   fallback.
2. ``lru_cache`` on parsed search patterns, compiled dialect rule tables, and compiled
   pattern regexes (with immutable ``_Block`` entries).
3. Streaming per-statement chunking (when safe) with vocabulary-filtered ``last_pos``
   indexing that skips ~90% of rules in O(1) and prevents O(N^2) backtracking.
4. Single-pass batched replacement with exact sequential tail resume on nested,
   unbalanced, or comment-fusing matches.

Temporary accelerator until upstream ``OHDSI/Circepy`` ships ``search(..., tokens=...)``;
automatically delegates to ``circe.sqlrender.translate`` once upstream supports
pre-tokenized search, or if ``fallback`` is monkeypatched, or if internal pattern tables
are unavailable.
"""

from __future__ import annotations

import bisect
import functools
import inspect
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

__all__ = ["make_fast_translator"]

_HINT_KEY_WORD = "hint"

# ASCII fast-path tokenizers matching circe.sqlrender.tokenizer.tokenize_sql:
#   - `--` line comments except `--hint` (case-insensitive)
#   - `/* ... */` block comments (checking `/` first so `/*/` closes at index 2)
#   - identifier/word runs (`isalnum() or '_' or '@'`), ASCII whitespace, single punctuation
_ASCII_OUTSIDE_RE = re.compile(
    rf"--(?!{re.escape(_HINT_KEY_WORD)})[^\n]*"
    r"|/\*(?:/|[\s\S]*?\*/|[\s\S]*\Z)"
    r"|([A-Za-z0-9_@]+)"
    r"|[ \t\n\r\x0b\x0c\x1c-\x1f]+"
    r"|([^\s])",
    re.IGNORECASE,
)
_ASCII_INSIDE_RE = re.compile(
    r"([A-Za-z0-9_@]+)"
    r"|[ \t\n\r\x0b\x0c\x1c-\x1f]+"
    r"|([^\s])"
)
_BLANK_LINES_RE = re.compile(r"(?m)^[ \t]*\r?\n")
_QUOTED_CONCAT_RE = re.compile(r"""(['\"])((?!\1).|\1{2})*\1""")
_SPLIT_SCAN_RE = re.compile(r"['\"();\-/]")
_SPARK_TAB_RE = re.compile(r"\t")
_SPARK_SPACES_RE = re.compile(r" +")
_SPARK_CRLF_RE = re.compile(r"\r\n")


@dataclass(slots=True)
class _Token:
    start: int
    end: int
    text: str
    in_quotes: bool


@dataclass(frozen=True, slots=True)
class _Block:
    start: int = 0
    end: int = 0
    text: str = ""
    in_quotes: bool = False
    is_variable: bool = False
    reg_ex: str | None = None


@dataclass(slots=True)
class _MatchedPattern:
    start: int = -1
    end: int = -1
    start_token: int = -1
    variable_to_value: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _CompiledRule:
    blocks: tuple[_Block, ...]
    required_literals: tuple[str, ...]
    tail_literals: tuple[str, ...]
    replacement: str
    can_batch: bool
    spans_semicolon_regex: bool


def _tokenize_unicode(sql: str) -> list[_Token]:
    """Fallback tokenizer for non-ASCII SQL preserving exact ``str.isalnum`` semantics."""
    tokens: list[_Token] = []
    append = tokens.append
    n = len(sql)
    start = 0
    cursor = 0
    comment_type1 = False
    comment_type2 = False
    in_sq = False
    in_dq = False

    while cursor < n:
        ch = sql[cursor]
        if comment_type1:
            if ch == "\n":
                comment_type1 = False
                start = cursor + 1
            cursor += 1
            continue
        if comment_type2:
            if ch == "/" and cursor > 0 and sql[cursor - 1] == "*":
                comment_type2 = False
                start = cursor + 1
            cursor += 1
            continue
        if not (ch.isalnum() or ch == "_" or ch == "@"):
            if cursor > start:
                append(_Token(start, cursor, sql[start:cursor], in_sq or in_dq))
            if (
                ch == "-"
                and cursor + 1 < n
                and sql[cursor + 1] == "-"
                and not in_sq
                and not in_dq
                and (n - cursor < 6 or sql[cursor + 2 : cursor + 6].lower() != _HINT_KEY_WORD)
            ):
                comment_type1 = True
            elif (
                ch == "/" and cursor + 1 < n and sql[cursor + 1] == "*" and not in_sq and not in_dq
            ):
                comment_type2 = True
            elif not ch.isspace():
                append(_Token(cursor, cursor + 1, ch, in_sq or in_dq))
                if ch == "'" and not in_dq:
                    in_sq = not in_sq
                if ch == '"' and not in_sq:
                    in_dq = not in_dq
            start = cursor + 1
            cursor += 1
        else:
            cursor += 1

    if cursor > start and not comment_type1 and not comment_type2:
        append(_Token(start, cursor, sql[start:cursor], in_sq or in_dq))
    return tokens


def tokenize_sql(sql: str) -> list[_Token]:
    """Split SQL into tokens identically to ``circe.sqlrender.tokenizer.tokenize_sql``."""
    if not sql.isascii():
        return _tokenize_unicode(sql)

    tokens: list[_Token] = []
    append = tokens.append
    in_sq = False
    in_dq = False
    pos = 0
    n = len(sql)
    outside_finditer = _ASCII_OUTSIDE_RE.finditer
    inside_finditer = _ASCII_INSIDE_RE.finditer

    while pos < n:
        if not in_sq and not in_dq:
            for m in outside_finditer(sql, pos):
                g1 = m.group(1)
                if g1 is not None:
                    append(_Token(m.start(), m.end(), g1, False))
                    continue
                g2 = m.group(2)
                if g2 is not None:
                    append(_Token(m.start(), m.end(), g2, False))
                    if g2 == "'":
                        in_sq = True
                        pos = m.end()
                        break
                    if g2 == '"':
                        in_dq = True
                        pos = m.end()
                        break
            else:
                break
        else:
            for m in inside_finditer(sql, pos):
                g1 = m.group(1)
                if g1 is not None:
                    append(_Token(m.start(), m.end(), g1, True))
                    continue
                g2 = m.group(2)
                if g2 is not None:
                    append(_Token(m.start(), m.end(), g2, True))
                    if (g2 == "'" and in_sq) or (g2 == '"' and in_dq):
                        in_sq = False
                        in_dq = False
                        pos = m.end()
                        break
            else:
                break
    return tokens


@functools.lru_cache(maxsize=512)
def _compile_regex(regex: str) -> re.Pattern[str]:
    return re.compile(regex, re.DOTALL | re.MULTILINE | re.IGNORECASE)


def _parse_blocks(pattern: str, error_cls: type[Exception]) -> tuple[_Block, ...]:
    tokens = tokenize_sql(pattern.lower())
    blocks: list[_Block] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        text = tok.text
        end = tok.end
        is_variable = len(text) > 2 and text[0] == "@"
        reg_ex: str | None = None
        if text == "@@" and i < n - 2 and tokens[i + 1].text == "(":
            escape = False
            nesting = 0
            for j in range(i + 2, n):
                if escape:
                    escape = False
                elif tokens[j].text == "\\":
                    escape = True
                elif tokens[j].text == "(":
                    nesting += 1
                elif tokens[j].text == ")":
                    if nesting == 0:
                        text = "@@" + tokens[j + 1].text
                        reg_ex = pattern[tokens[i + 1].end : tokens[j].start]
                        end = tokens[j + 1].end
                        is_variable = True
                        i = j + 1
                        break
                    nesting -= 1
        blocks.append(
            _Block(
                start=tok.start,
                end=end,
                text=text,
                in_quotes=tok.in_quotes,
                is_variable=is_variable,
                reg_ex=reg_ex,
            )
        )
        i += 1

    if blocks and (
        (blocks[0].is_variable and blocks[0].reg_ex is None)
        or (blocks[-1].is_variable and blocks[-1].reg_ex is None)
    ):
        raise error_cls(
            "Error in search pattern: pattern cannot start or end with a non-regex variable: "
            + pattern
        )
    return tuple(blocks)


@functools.lru_cache(maxsize=4096)
def _parse_pattern_cached(
    pattern: str, error_cls: type[Exception]
) -> tuple[tuple[_Block, ...], tuple[str, ...], tuple[str, ...], bool, bool]:
    blocks = _parse_blocks(pattern, error_cls)
    required = tuple(dict.fromkeys(b.text for b in blocks if not b.is_variable))
    tail = (
        tuple(dict.fromkeys(b.text for b in blocks[1:] if not b.is_variable))
        if blocks and not blocks[0].is_variable
        else ()
    )
    has_mid_semi = any(not b.is_variable and b.text == ";" for b in blocks[:-1])
    spans_semi_re = any(
        b.is_variable
        and b.reg_ex is not None
        and _compile_regex(b.reg_ex).fullmatch(";\n") is not None
        for b in blocks
    )
    return blocks, required, tail, has_mid_semi, spans_semi_re


def _matches(regex: str, string: str) -> bool:
    return bool(_compile_regex(regex).fullmatch(string))


def _matches_end(regex: str, string: str) -> int:
    trimmed = string.rstrip()
    start = -1
    for m in _compile_regex(regex).finditer(trimmed):
        if m.end() == len(trimmed):
            start = m.start()
    return start


def _search_with_end(
    sql: str,
    tokens: Sequence[_Token],
    parsed_pattern: Sequence[_Block],
    start_token: int = 0,
    *,
    max_start: int | None = None,
) -> tuple[_MatchedPattern, int]:
    """Find the next match of ``parsed_pattern`` at or after ``start_token``."""
    if not parsed_pattern:
        return _MatchedPattern(), -1

    match_count = 0
    var_start = 0
    nest_stack: list[str] = []
    in_pattern_quote = False
    matched = _MatchedPattern()
    n_tokens = len(tokens)
    n_pat = len(parsed_pattern)
    first_block = parsed_pattern[0]
    first_is_plain = not first_block.is_variable
    first_text = first_block.text
    start_limit = n_tokens if max_start is None or max_start > n_tokens else max_start
    cursor = start_token

    while cursor < n_tokens:
        if match_count == 0 and first_is_plain:
            while cursor < start_limit:
                tok = tokens[cursor]
                if tok.text == first_text and not tok.in_quotes:
                    break
                cursor += 1
            if cursor >= start_limit:
                break

        token = tokens[cursor]
        block = parsed_pattern[match_count]

        if block.is_variable:
            if block.reg_ex is not None and (
                match_count == n_pat - 1 or parsed_pattern[match_count + 1].is_variable
            ):
                m = _compile_regex(block.reg_ex).match(sql[token.start :])
                if m and m.start() == 0:
                    if match_count == 0:
                        matched.start = token.start
                        matched.start_token = cursor
                    end_pos = token.start + m.end()
                    matched.variable_to_value[block.text] = sql[token.start : end_pos]
                    match_count += 1
                    if match_count == n_pat:
                        matched.end = end_pos
                        while cursor < n_tokens and tokens[cursor].start < end_pos:
                            cursor += 1
                        return matched, cursor
                    if parsed_pattern[match_count].is_variable:
                        var_start = end_pos
                    while cursor < n_tokens and tokens[cursor].start < end_pos:
                        cursor += 1
                    cursor -= 1
                else:
                    match_count = 0
                cursor += 1
                continue

            if (
                not nest_stack
                and match_count < n_pat - 1
                and token.text == parsed_pattern[match_count + 1].text
            ):
                if block.reg_ex is not None and match_count == 0:
                    m_end = _matches_end(block.reg_ex, sql[var_start : token.start])
                    if m_end != -1:
                        matched.variable_to_value[block.text] = sql[var_start + m_end : token.start]
                        matched.start = var_start + m_end
                        matched.start_token = cursor
                        match_count += 2
                        if match_count == n_pat:
                            matched.end = token.end
                            return matched, cursor + 1
                        if parsed_pattern[match_count].is_variable:
                            var_start = tokens[cursor + 1].start if cursor < n_tokens - 1 else -1
                        if token.text in ("'", '"'):
                            in_pattern_quote = not in_pattern_quote
                    else:
                        match_count = 0
                        cursor = matched.start_token
                elif block.reg_ex is not None and not _matches(
                    block.reg_ex, sql[var_start : token.start]
                ):
                    match_count = 0
                    cursor = matched.start_token
                else:
                    matched.variable_to_value[block.text] = sql[var_start : token.start]
                    match_count += 2
                    if match_count == n_pat:
                        matched.end = token.end
                        return matched, cursor + 1
                    if parsed_pattern[match_count].is_variable:
                        var_start = tokens[cursor + 1].start if cursor < n_tokens - 1 else -1
                    if token.text in ("'", '"'):
                        in_pattern_quote = not in_pattern_quote
                cursor += 1
                continue

            if (
                match_count != 0
                and not nest_stack
                and not in_pattern_quote
                and token.text in (";", ")")
            ):
                match_count = 0
                cursor = matched.start_token + 1
                continue

            if nest_stack:
                top = nest_stack[-1]
                if top in ('"', "'"):
                    if token.text == top:
                        nest_stack.pop()
                elif token.text in ('"', "'") or (not in_pattern_quote and token.text == "("):
                    nest_stack.append(token.text)
                elif not in_pattern_quote and token.text == ")" and top == "(":
                    nest_stack.pop()
            elif token.text in ('"', "'") or (not in_pattern_quote and token.text == "("):
                nest_stack.append(token.text)
            cursor += 1
            continue

        if token.text == block.text and (match_count != 0 or not token.in_quotes):
            if match_count == 0:
                matched.start = token.start
                matched.start_token = cursor
            match_count += 1
            if match_count == n_pat:
                matched.end = token.end
                return matched, cursor + 1
            if parsed_pattern[match_count].is_variable:
                var_start = tokens[cursor + 1].start if cursor < n_tokens - 1 else -1
            if token.text in ("'", '"'):
                in_pattern_quote = not in_pattern_quote
        elif match_count != 0:
            match_count = 0
            cursor = matched.start_token

        cursor += 1
        if match_count != 0 and cursor >= n_tokens:
            match_count = 0
            cursor = matched.start_token + 1

    matched.start = -1
    return matched, -1


def _substitute(replace_pattern: str, variables: dict[str, str]) -> str:
    replacement = replace_pattern
    for var_name, var_value in variables.items():
        replacement = replacement.replace(var_name, var_value)
    return replacement


def _has_balanced_state(text: str) -> bool:
    """Return True if ``text`` leaves quote and comment state completely closed."""
    in_sq = False
    in_dq = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if not in_sq and not in_dq:
            if (
                ch == "-"
                and i + 1 < n
                and text[i + 1] == "-"
                and (n - i < 6 or text[i + 2 : i + 6].lower() != _HINT_KEY_WORD)
            ):
                nl = text.find("\n", i + 2)
                if nl == -1:
                    return False
                i = nl + 1
                continue
            if ch == "/" and i + 1 < n and text[i + 1] == "*":
                end = text.find("*/", i + 1)
                if end == -1:
                    return False
                i = end + 2
                continue
            if ch == "'":
                in_sq = True
            elif ch == '"':
                in_dq = True
        elif (ch == "'" and in_sq) or (ch == '"' and in_dq):
            in_sq = False
            in_dq = False
        i += 1
    return not in_sq and not in_dq


def _chunk_ends_cleanly(sql: str) -> bool:
    """Return True if ``sql`` ends with closed quotes/comments and balanced parens."""
    n = len(sql)
    pos = 0
    depth = 0
    in_sq = False
    in_dq = False
    find_interesting = _SPLIT_SCAN_RE.search
    while pos < n:
        m = find_interesting(sql, pos)
        if m is None:
            break
        idx = m.start()
        ch = sql[idx]
        if in_sq:
            if ch == "'":
                in_sq = False
            pos = idx + 1
            continue
        if in_dq:
            if ch == '"':
                in_dq = False
            pos = idx + 1
            continue
        if ch == "-":
            if (
                idx + 1 < n
                and sql[idx + 1] == "-"
                and (n - idx < 6 or sql[idx + 2 : idx + 6].lower() != _HINT_KEY_WORD)
            ):
                nl = sql.find("\n", idx + 2)
                if nl == -1:
                    return False
                pos = nl + 1
                continue
            pos = idx + 1
            continue
        if ch == "/":
            if idx + 1 < n and sql[idx + 1] == "*":
                end = sql.find("*/", idx + 1)
                if end == -1:
                    return False
                pos = end + 2
                continue
            pos = idx + 1
            continue
        if ch == "'":
            in_sq = True
        elif ch == '"':
            in_dq = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
        pos = idx + 1
    return not in_sq and not in_dq and depth == 0


def _fuses_boundary(sql: str, start: int, end: int, rep: str) -> bool:
    """Return True if replacing ``sql[start:end]`` with ``rep`` fuses a comment or words."""
    n = len(sql)
    left = sql[start - 1] if start > 0 else ""
    right = sql[end] if end < n else ""
    if not rep:
        if left and right:
            if (left + right) in ("--", "/*"):
                return True
            if (left.isalnum() or left in "_@") and (right.isalnum() or right in "_@"):
                return True
        return False
    if left and (left + rep[0]) in ("--", "/*"):
        return True
    return bool(right and (rep[-1] + right) in ("--", "/*"))


def _can_batch_rule(parsed_pattern: Sequence[_Block], replace_pattern: str) -> bool:
    if not parsed_pattern:
        return False
    first_block = parsed_pattern[0]
    last_block = parsed_pattern[-1]
    first_text = first_block.text
    if (
        first_block.is_variable
        or (last_block.is_variable and last_block.reg_ex is not None)
        or replace_pattern.startswith("@@")
        or first_text in ("'", '"')
        or first_text in replace_pattern.lower()
        or not _has_balanced_state(replace_pattern)
    ):
        return False
    if replace_pattern == "":
        return len(parsed_pattern) == 1
    return len(tokenize_sql(replace_pattern)) > 0


def _sequential_replace_from(
    sql: str,
    tokens: list[_Token],
    parsed_pattern: Sequence[_Block],
    replace_pattern: str,
    start_token: int,
    changed: bool,
) -> tuple[str, list[_Token], bool]:
    first_text = parsed_pattern[0].text
    matched, _ = _search_with_end(sql, tokens, parsed_pattern, start_token)
    while matched.start != -1:
        changed = True
        rep = _substitute(replace_pattern, matched.variable_to_value)
        sql = sql[: matched.start] + rep + sql[matched.end :]
        repl_tokens = tokenize_sql(rep)
        delta = 0 if len(repl_tokens) == 0 else 1
        if (
            delta > 0
            and replace_pattern.startswith("@@")
            and rep.lower().strip().startswith(first_text)
        ):
            delta = 0
        tokens = []
        tokens = tokenize_sql(sql.lower())
        matched, _ = _search_with_end(sql, tokens, parsed_pattern, matched.start_token + delta)
    return sql, tokens, changed


def _search_and_replace_tokens(
    sql: str,
    tokens: list[_Token],
    parsed_pattern: Sequence[_Block],
    replace_pattern: str,
    can_batch: bool,
    *,
    max_start: int | None = None,
) -> tuple[str, list[_Token], bool]:
    if not parsed_pattern:
        return sql, tokens, False

    if not can_batch:
        matched, _ = _search_with_end(sql, tokens, parsed_pattern, 0, max_start=max_start)
        if matched.start == -1:
            return sql, tokens, False
        return _sequential_replace_from(
            sql, tokens, parsed_pattern, replace_pattern, matched.start_token, False
        )

    first_text = parsed_pattern[0].text
    edits: list[tuple[int, int, str]] = []
    byte_shift = 0
    fallback_byte: int | None = None
    cursor = 0
    while True:
        matched, end_tok = _search_with_end(
            sql, tokens, parsed_pattern, cursor, max_start=max_start
        )
        if matched.start == -1:
            break
        rep = _substitute(replace_pattern, matched.variable_to_value)
        if (
            first_text in rep.lower()
            or not _has_balanced_state(rep)
            or _fuses_boundary(sql, matched.start, matched.end, rep)
        ):
            fallback_byte = matched.start + byte_shift
            break
        edits.append((matched.start, matched.end, rep))
        byte_shift += len(rep) - (matched.end - matched.start)
        cursor = end_tok

    changed = False
    if edits:
        changed = True
        parts: list[str] = []
        prev = 0
        for start_idx, end_idx, rep in edits:
            parts.append(sql[prev:start_idx])
            parts.append(rep)
            prev = end_idx
        parts.append(sql[prev:])
        sql = "".join(parts)
        tokens = []
        tokens = tokenize_sql(sql.lower())

    if fallback_byte is None:
        return sql, tokens, changed

    starts = [t.start for t in tokens]
    resume_tok = bisect.bisect_left(starts, fallback_byte)
    return _sequential_replace_from(
        sql, tokens, parsed_pattern, replace_pattern, resume_tok, changed
    )


def _split_line_statements(sql: str) -> list[str]:
    """Split ``sql`` after line-ending top-level semicolons without allocating tokens."""
    chunks: list[str] = []
    n = len(sql)
    pos = 0
    prev = 0
    depth = 0
    in_sq = False
    in_dq = False
    find_interesting = _SPLIT_SCAN_RE.search

    while pos < n:
        m = find_interesting(sql, pos)
        if m is None:
            break
        idx = m.start()
        ch = sql[idx]
        if in_sq:
            if ch == "'":
                in_sq = False
            pos = idx + 1
            continue
        if in_dq:
            if ch == '"':
                in_dq = False
            pos = idx + 1
            continue
        if ch == "-":
            if (
                idx + 1 < n
                and sql[idx + 1] == "-"
                and (n - idx < 6 or sql[idx + 2 : idx + 6].lower() != _HINT_KEY_WORD)
            ):
                nl = sql.find("\n", idx + 2)
                if nl == -1:
                    break
                pos = nl + 1
                continue
            pos = idx + 1
            continue
        if ch == "/":
            if idx + 1 < n and sql[idx + 1] == "*":
                end = sql.find("*/", idx + 1)
                if end == -1:
                    break
                pos = end + 2
                continue
            pos = idx + 1
            continue
        if ch == "'":
            in_sq = True
            pos = idx + 1
            continue
        if ch == '"':
            in_dq = True
            pos = idx + 1
            continue
        if ch == "(":
            depth += 1
            pos = idx + 1
            continue
        if ch == ")":
            if depth > 0:
                depth -= 1
            pos = idx + 1
            continue

        pos = idx + 1
        if depth == 0:
            end = pos
            while end < n and sql[end] in " \t":
                end += 1
            if end == n:
                chunks.append(sql[prev:end])
                prev = end
                pos = end
            elif sql[end] == "\n":
                end += 1
                chunks.append(sql[prev:end])
                prev = end
                pos = end
            elif sql[end] == "\r" and end + 1 < n and sql[end + 1] == "\n":
                end += 2
                chunks.append(sql[prev:end])
                prev = end
                pos = end

    if prev < n:
        chunks.append(sql[prev:])
    return chunks if chunks else [sql]


def _index_vocab(tokens: Sequence[_Token], vocab: frozenset[str]) -> dict[str, int]:
    last_pos: dict[str, int] = {}
    for idx, tok in enumerate(tokens):
        txt = tok.text
        if txt in vocab:
            last_pos[txt] = idx
    return last_pos


def _translate_chunk(
    sql: str,
    compiled_rules: tuple[_CompiledRule, ...],
    vocab: frozenset[str],
) -> str:
    tokens = tokenize_sql(sql.lower())
    last_pos = _index_vocab(tokens, vocab)
    blank_stripped = False

    for rule_idx, rule in enumerate(compiled_rules):
        if rule_idx == 1 and not blank_stripped:
            stripped = _BLANK_LINES_RE.sub("", sql)
            blank_stripped = True
            if stripped != sql:
                sql = stripped
                tokens = []
                tokens = tokenize_sql(sql.lower())
                last_pos = _index_vocab(tokens, vocab)

        req = rule.required_literals
        if req and not all(r in last_pos for r in req):
            continue

        max_start = min(last_pos[r] for r in rule.tail_literals) if rule.tail_literals else None
        sql, tokens, changed = _search_and_replace_tokens(
            sql,
            tokens,
            rule.blocks,
            rule.replacement,
            rule.can_batch,
            max_start=max_start,
        )
        if changed:
            stripped = _BLANK_LINES_RE.sub("", sql)
            blank_stripped = True
            if stripped != sql:
                sql = stripped
                tokens = []
                tokens = tokenize_sql(sql.lower())
            last_pos = _index_vocab(tokens, vocab)

    return sql


def _replace_with_concat(val: str) -> str:
    """Fast equivalent of ``circe.sqlrender.translator._replace_with_concat`` (0.3.0)."""
    result: list[str] = []
    pos = 0
    for m in _QUOTED_CONCAT_RE.finditer(val):
        if m.start() > pos:
            result.append(val[pos : m.start()])
        token = m.group()
        if "''" in token and token != "''":
            inner = token[1:-1]
            parts: list[str] = []
            for seg in inner.split("''"):
                if seg:
                    escaped = (
                        seg.replace("'", "")
                        .replace("\\", "\\\\")
                        .replace('"', "\\042")
                        .replace("/", "\\/")
                    )
                    parts.append("'" + escaped + "'")
                parts.append("'\\047'")
            parts.pop()
            result.append("CONCAT(" + ",".join(parts) + ")")
        else:
            result.append(token)
        pos = m.end()
    if pos < len(val):
        result.append(val[pos:])
    return "".join(result)


def _fast_spark_create_table(sql: str, error_cls: type[Exception]) -> str:
    """Fast equivalent of ``circe.sqlrender.bigquery_spark._spark_create_table`` (0.3.0)."""
    if not sql.endswith(";"):
        sql += ";"
    low = sql.lower()
    if "create" not in low or "table" not in low:
        return sql.replace(";", "")

    parsed, _, _, _, _ = _parse_pattern_cached("create table @@table (@@definition)", error_cls)
    sql_normalized = _SPARK_SPACES_RE.sub(" ", _SPARK_TAB_RE.sub(" ", sql.strip()))
    tokens = tokenize_sql(sql_normalized.lower())
    create_table_match, _ = _search_with_end(sql_normalized, tokens, parsed, 0)
    if create_table_match.start == -1:
        return sql.replace(";", "")

    table_name = create_table_match.variable_to_value.get("@@table", "")
    definition_list = create_table_match.variable_to_value.get("@@definition", "")
    if not table_name or not definition_list:
        return sql.replace(";", "")

    table_name = _SPARK_CRLF_RE.sub("", table_name)
    definition_list = definition_list.lower().replace("\r\n", "").replace(" as ", " ")

    column_names: list[str] = []
    for entry in definition_list.split(","):
        parts = entry.strip().split(" ")
        if len(parts) >= 2:
            column_names.append(f"\tCAST(NULL AS {parts[1]}) AS {parts[0]}")

    prefix = sql[: create_table_match.start]
    rewritten = (
        prefix + "SELECT " + ",\r\n".join(column_names) + " INTO " + table_name + " WHERE 1 = 0"
    )
    return rewritten.replace(";", "")


def _fast_translate_spark(
    sql: str,
    split_sql: Callable[[str], Sequence[str]],
    error_cls: type[Exception],
) -> str:
    splits = list(split_sql(sql))
    for i, stmt in enumerate(splits):
        splits[i] = _fast_spark_create_table(stmt, error_cls)
    if len(splits) > 1 or sql.strip().endswith(";"):
        return ";\r\n".join(splits).strip() + ";"
    return ";\r\n".join(splits).strip()


def _build_fast_translator(
    load_patterns: Callable[[], dict[str, list[tuple[str, str]]]],
    get_global_session_id: Callable[[], str],
    sql_translate_error: type[Exception],
    split_sql_fn: Callable[[str], Sequence[str]],
) -> Callable[..., str]:
    """Construct the fast translator bound to ``load_patterns`` and ``split_sql_fn``."""

    @functools.lru_cache(maxsize=64)
    def _compile_dialect(
        patterns_id: int,
        target_dialect: str,
        session_id: str,
        oracle_temp_prefix: str,
    ) -> tuple[tuple[_CompiledRule, ...], frozenset[str], bool, tuple[_CompiledRule, ...]]:
        del patterns_id
        replacement_patterns = load_patterns()[target_dialect]
        compiled: list[_CompiledRule] = []
        vocab: set[str] = set()
        any_mid_semi = False
        semi_regex_rules: list[_CompiledRule] = []
        for pattern, replacement in replacement_patterns:
            blocks, req, tail, has_mid_semi, spans_semi_re = _parse_pattern_cached(
                pattern, sql_translate_error
            )
            if has_mid_semi:
                any_mid_semi = True
            rep = replacement.replace("%session_id%", session_id).replace(
                "%temp_prefix%", oracle_temp_prefix
            )
            rule = _CompiledRule(
                blocks=blocks,
                required_literals=req,
                tail_literals=tail,
                replacement=rep,
                can_batch=_can_batch_rule(blocks, rep),
                spans_semicolon_regex=spans_semi_re,
            )
            compiled.append(rule)
            vocab.update(req)
            if spans_semi_re:
                semi_regex_rules.append(rule)
        return tuple(compiled), frozenset(vocab), any_mid_semi, tuple(semi_regex_rules)

    def fast_translate(
        sql: str,
        target_dialect: str,
        session_id: str | None = None,
        temp_emulation_schema: str | None = None,
    ) -> str:
        patterns = load_patterns()
        if session_id is None:
            session_id = get_global_session_id()
        else:
            if len(session_id) != 8:
                raise sql_translate_error(f"Session ID has length {len(session_id)}, should be 8")
            if not session_id[0].isalpha():
                raise sql_translate_error("Session ID does not start with a letter")
            for ch in session_id[1:]:
                if not ch.isalnum():
                    raise sql_translate_error(f"Illegal character in session ID: {ch}")

        oracle_temp_prefix = "" if temp_emulation_schema is None else temp_emulation_schema + "."
        if target_dialect not in patterns:
            supported = ", ".join(sorted(patterns.keys()))
            raise sql_translate_error(
                f"Don't know how to translate to {target_dialect}. "
                f"Valid target dialects are {supported}"
            )

        lower = target_dialect.lower()
        if lower == "bigquery":
            from circe.sqlrender.bigquery_spark import translate_bigquery

            sql = translate_bigquery(sql)
        elif lower == "spark":
            sql = _fast_translate_spark(sql, split_sql_fn, sql_translate_error)

        compiled, vocab, any_mid_semi, semi_regex_rules = _compile_dialect(
            id(patterns),
            target_dialect,
            session_id,
            oracle_temp_prefix,
        )

        can_split = not any_mid_semi
        if can_split and semi_regex_rules:
            sql_low = sql.lower()
            for rule in semi_regex_rules:
                if not rule.required_literals or all(
                    lit in sql_low for lit in rule.required_literals
                ):
                    can_split = False
                    break

        chunks = _split_line_statements(sql) if can_split else [sql]
        if len(chunks) > 1:
            out_chunks: list[str] = []
            fell_back = False
            last_idx = len(chunks) - 1
            for idx, chunk in enumerate(chunks):
                translated_chunk = _translate_chunk(chunk, compiled, vocab)
                if idx < last_idx and not _chunk_ends_cleanly(translated_chunk):
                    fell_back = True
                    break
                out_chunks.append(translated_chunk)
            translated = (
                _translate_chunk(sql, compiled, vocab) if fell_back else "".join(out_chunks)
            )
        else:
            translated = _translate_chunk(sql, compiled, vocab)

        translated = _BLANK_LINES_RE.sub("", translated)
        if lower in ("impala", "bigquery", "spark"):
            translated = _replace_with_concat(translated)
        return translated

    return fast_translate


def make_fast_translator(
    fallback: Callable[..., str],
    *,
    split_sql: Callable[[str], Sequence[str]] | None = None,
) -> Callable[..., str]:
    """Return a fast SqlRender ``translate`` callable, falling back if CircePy changed."""
    try:
        import circe.sqlrender.patterns as _patterns
        import circe.sqlrender.translator as _translator

        if fallback is not _translator.translate:
            return fallback
        if "tokens" in inspect.signature(_translator.search).parameters:
            return fallback

        load_patterns: Callable[[], dict[str, list[tuple[str, str]]]] = _patterns.load_patterns
        get_global_session_id: Callable[[], str] = _patterns.get_global_session_id
        sql_translate_error: type[Exception] = _translator.SqlTranslateError
        if split_sql is None:
            import circe.sqlrender.splitter as _splitter

            split_sql_fn: Callable[[str], Sequence[str]] = _splitter.split_sql
        else:
            split_sql_fn = split_sql
    except (ImportError, AttributeError, TypeError, ValueError):
        return fallback

    return _build_fast_translator(
        load_patterns,
        get_global_session_id,
        sql_translate_error,
        split_sql_fn,
    )
