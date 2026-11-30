"""Pure-stdlib SQL tokenizer, comment/literal stripper, and token-aware table rewriter."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from prognos._sqlopt.dialects import dialect_spec

__all__ = [
    "StatementInfo",
    "Token",
    "classify_statement",
    "extract_created_tables",
    "rewrite_table_refs",
    "split_leading_comments",
    "strip_comments",
    "strip_comments_and_strings",
    "tokenize",
]

_DOLLAR_TAG_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)?\$")
_TABLE_CTX_PREV = frozenset({"FROM", "JOIN", "INTO", "TABLE", "ANALYZE", "TRUNCATE", "UPDATE"})


@dataclass(frozen=True, slots=True)
class Token:
    """One lexical SQL token."""

    kind: str
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class StatementInfo:
    """Structural classification of one SQL statement."""

    kind: str
    target_ref: str | None = None
    is_temp: bool = False


def tokenize(sql: str) -> list[Token]:
    """Tokenize ``sql`` preserving comments, literals, quoted identifiers, and $$ strings."""
    tokens: list[Token] = []
    n = len(sql)
    i = 0
    while i < n:
        ch = sql[i]

        # Whitespace
        if ch in " \t\r\n\f\v":
            j = i + 1
            while j < n and sql[j] in " \t\r\n\f\v":
                j += 1
            tokens.append(Token("space", sql[i:j], i, j))
            i = j
            continue

        # Line comment: -- ...
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            nl = sql.find("\n", i + 2)
            j = n if nl == -1 else nl
            tokens.append(Token("line_comment", sql[i:j], i, j))
            i = j
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            j = n if end == -1 else end + 2
            tokens.append(Token("block_comment", sql[i:j], i, j))
            i = j
            continue

        # Single-quoted string literal: '...' (with '' escape)
        if ch == "'":
            j = i + 1
            while j < n:
                if sql[j] == "'":
                    if j + 1 < n and sql[j + 1] == "'":
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            tokens.append(Token("string", sql[i:j], i, j))
            i = j
            continue

        # PostgreSQL dollar-quoted string: $$...$$ or $tag$...$tag$
        if ch == "$":
            m = _DOLLAR_TAG_RE.match(sql, i)
            if m is not None:
                tag = m.group(0)
                close = sql.find(tag, m.end())
                j = n if close == -1 else close + len(tag)
                tokens.append(Token("dollar_string", sql[i:j], i, j))
                i = j
                continue

        # Double-quoted or backtick-quoted identifier
        if ch in ('"', "`"):
            quote = ch
            j = i + 1
            while j < n:
                if sql[j] == quote:
                    if j + 1 < n and sql[j + 1] == quote:
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            tokens.append(Token("quoted_ident", sql[i:j], i, j))
            i = j
            continue

        # T-SQL bracket-quoted identifier: [...] (with ]] escape)
        if ch == "[":
            j = i + 1
            while j < n:
                if sql[j] == "]":
                    if j + 1 < n and sql[j + 1] == "]":
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            tokens.append(Token("quoted_ident", sql[i:j], i, j))
            i = j
            continue

        # Numbers
        if ch.isdigit():
            j = i + 1
            while j < n and (sql[j].isdigit() or sql[j] == "."):
                j += 1
            tokens.append(Token("number", sql[i:j], i, j))
            i = j
            continue

        # Word / identifier (including leading # for SQL Server temp tables)
        if ch.isalpha() or ch in "_#":
            j = i + 1
            while j < n and (sql[j].isalnum() or sql[j] in "_$#"):
                j += 1
            tokens.append(Token("word", sql[i:j], i, j))
            i = j
            continue

        tokens.append(Token("punct", ch, i, i + 1))
        i += 1

    return tokens


def strip_comments(sql: str) -> str:
    """Replace comments with spaces while preserving string literals and identifiers."""
    parts: list[str] = []
    for tok in tokenize(sql):
        if tok.kind in ("line_comment", "block_comment"):
            parts.append(" ")
        else:
            parts.append(tok.text)
    return "".join(parts)


def strip_comments_and_strings(sql: str) -> str:
    """Replace comments and string literals with spaces while preserving SQL structure."""
    parts: list[str] = []
    for tok in tokenize(sql):
        if tok.kind in ("line_comment", "block_comment", "string", "dollar_string"):
            parts.append(" ")
        else:
            parts.append(tok.text)
    return "".join(parts)


def split_leading_comments(sql: str) -> tuple[str, str]:
    """Split leading whitespace/comment prefix (such as ``COVARIATE_TAG``) from SQL body."""
    tokens = tokenize(sql)
    split_at = 0
    saw_comment = False
    for tok in tokens:
        if tok.kind in ("line_comment", "block_comment"):
            saw_comment = True
            split_at = tok.end
        elif tok.kind == "space":
            if saw_comment:
                split_at = tok.end
        else:
            break
    if not saw_comment:
        return "", sql
    return sql[:split_at], sql[split_at:]


def _code_tokens(tokens: Sequence[Token]) -> list[Token]:
    return [tok for tok in tokens if tok.kind not in ("space", "line_comment", "block_comment")]


def _read_table_ref(code: Sequence[Token], start: int) -> tuple[str, int]:
    """Read a possibly schema-qualified table reference starting at ``code[start]``."""
    parts = [code[start].text]
    idx = start + 1
    while idx + 1 < len(code) and code[idx].text == ".":
        nxt = code[idx + 1]
        if nxt.kind in ("word", "quoted_ident"):
            parts.append(".")
            parts.append(nxt.text)
            idx += 2
        else:
            break
    return "".join(parts), idx


def extract_created_tables(
    sql: str,
    *,
    dialect: str,
    temp_emulation_schema: str | None = None,
    session_id: str | None = None,
    target_table: str | None = None,
) -> list[str]:
    """Return temporary, unlogged, or session-emulated table refs created by ``sql``."""
    spec = dialect_spec(dialect)
    code = _code_tokens(tokenize(sql))
    if not code:
        return []
    target_parts = spec.unquote_ref(target_table) if target_table is not None else None
    prefix = f"{temp_emulation_schema}.{session_id}" if temp_emulation_schema else session_id
    refs: list[str] = []

    def _add(ref: str) -> None:
        if ref not in refs:
            refs.append(ref)

    n = len(code)
    for i, tok in enumerate(code):
        upper = tok.text.upper() if tok.kind == "word" else ""
        if upper == "CREATE":
            j = i + 1
            if j < n and code[j].kind == "word" and code[j].text.upper() == "OR":
                j += 1
                if j < n and code[j].kind == "word" and code[j].text.upper() == "REPLACE":
                    j += 1
            is_temp_or_unlogged = False
            if (
                j < n
                and code[j].kind == "word"
                and code[j].text.upper()
                in (
                    "TEMP",
                    "TEMPORARY",
                    "UNLOGGED",
                )
            ):
                is_temp_or_unlogged = True
                j += 1
            if j < n and code[j].kind == "word" and code[j].text.upper() == "TABLE":
                j += 1
                if (
                    j + 2 < n
                    and code[j].kind == "word"
                    and code[j].text.upper() == "IF"
                    and code[j + 1].text.upper() == "NOT"
                    and code[j + 2].text.upper() == "EXISTS"
                ):
                    j += 3
                if j < n and code[j].kind in ("word", "quoted_ident"):
                    ref, _ = _read_table_ref(code, j)
                    ref_parts = spec.unquote_ref(ref)
                    if target_parts is not None and ref_parts == target_parts:
                        continue
                    if is_temp_or_unlogged:
                        _add(ref)
                    elif ref.startswith("#"):
                        _add(ref)
                    elif session_id is not None and (
                        (prefix is not None and ref.startswith(prefix))
                        or ref_parts[-1].startswith(session_id)
                    ):
                        _add(ref)
        elif upper == "INTO":
            # Detect T-SQL `SELECT ... INTO #temp` while skipping `INSERT INTO ...`
            if i > 0 and code[i - 1].kind == "word" and code[i - 1].text.upper() == "INSERT":
                continue
            if i + 1 < n and code[i + 1].kind in ("word", "quoted_ident"):
                ref, _ = _read_table_ref(code, i + 1)
                if ref.startswith("#") or (
                    len(spec.unquote_ref(ref)) == 1 and spec.unquote_ref(ref)[0].startswith("#")
                ):
                    _add(ref)
    return refs


def classify_statement(sql: str) -> StatementInfo:
    """Classify one SQL statement into its high-level operation and target table ref."""
    code = _code_tokens(tokenize(sql))
    if not code:
        return StatementInfo("other")

    first = code[0].text.upper() if code[0].kind == "word" else ""
    n = len(code)

    if first == "TRUNCATE":
        j = 1
        if j < n and code[j].kind == "word" and code[j].text.upper() == "TABLE":
            j += 1
        if j < n and code[j].kind in ("word", "quoted_ident"):
            ref, _ = _read_table_ref(code, j)
            return StatementInfo("truncate", ref)
        return StatementInfo("truncate")

    if first == "DROP" and n >= 2 and code[1].kind == "word":
        obj = code[1].text.upper()
        if obj in ("TABLE", "VIEW"):
            j = 2
            if j + 1 < n and code[j].kind == "word" and code[j].text.upper() == "IF":
                if code[j + 1].text.upper() == "EXISTS":
                    j += 2
            kind = "drop" if obj == "TABLE" else "drop_view"
            if j < n and code[j].kind in ("word", "quoted_ident"):
                ref, _ = _read_table_ref(code, j)
                return StatementInfo(kind, ref)
            return StatementInfo(kind)

    if first == "INSERT" and n >= 3 and code[1].kind == "word" and code[1].text.upper() == "INTO":
        ref, _ = _read_table_ref(code, 2)
        return StatementInfo("insert", ref)

    if first in ("ANALYZE", "ANALYSE"):
        if n >= 2 and code[1].kind in ("word", "quoted_ident"):
            ref, _ = _read_table_ref(code, 1)
            return StatementInfo("analyze", ref)
        return StatementInfo("analyze")

    if first == "DELETE":
        j = 1
        if j < n and code[j].kind == "word" and code[j].text.upper() == "FROM":
            j += 1
        if j < n and code[j].kind in ("word", "quoted_ident"):
            ref, _ = _read_table_ref(code, j)
            return StatementInfo("delete", ref)
        return StatementInfo("delete")

    if first == "CREATE":
        j = 1
        if j + 1 < n and code[j].kind == "word" and code[j].text.upper() == "OR":
            if code[j + 1].text.upper() == "REPLACE":
                j += 2
        is_temp = False
        is_unlogged = False
        if j < n and code[j].kind == "word":
            mod = code[j].text.upper()
            if mod in ("TEMP", "TEMPORARY"):
                is_temp = True
                j += 1
            elif mod == "UNLOGGED":
                is_unlogged = True
                j += 1
        if j < n and code[j].kind == "word" and code[j].text.upper() in ("TABLE", "VIEW"):
            is_view = code[j].text.upper() == "VIEW"
            j += 1
            if (
                j + 2 < n
                and code[j].kind == "word"
                and code[j].text.upper() == "IF"
                and code[j + 1].text.upper() == "NOT"
                and code[j + 2].text.upper() == "EXISTS"
            ):
                j += 3
            if j < n and code[j].kind in ("word", "quoted_ident"):
                ref, _ = _read_table_ref(code, j)
                if is_view:
                    kind = "create_temp_view" if is_temp else "create_view"
                else:
                    kind = (
                        "create_temp"
                        if is_temp
                        else ("create_unlogged" if is_unlogged else "create_table")
                    )
                return StatementInfo(kind, ref, is_temp=is_temp)

    return StatementInfo("other")


def rewrite_table_refs(sql: str, mapping: Mapping[str, str]) -> str:
    """Replace bare temp table names in ``mapping`` with qualified SQL references.

    Tokens inside comments, string literals, dollar-quoted strings, and member lookups
    preceded by ``.`` are never modified. Matching compares lower-cased unquoted names.
    """
    if not mapping:
        return sql
    lower_map = {k.lower(): v for k, v in mapping.items()}
    tokens = tokenize(sql)
    code_indices = [
        idx
        for idx, tok in enumerate(tokens)
        if tok.kind not in ("space", "line_comment", "block_comment")
    ]
    out = [tok.text for tok in tokens]
    in_create_index_on = False

    for pos, tok_idx in enumerate(code_indices):
        tok = tokens[tok_idx]
        if tok.kind == "word":
            upper = tok.text.upper()
            if upper == "CREATE" and pos + 1 < len(code_indices):
                nxt_tok = tokens[code_indices[pos + 1]]
                if nxt_tok.kind == "word" and nxt_tok.text.upper() in ("INDEX", "UNIQUE"):
                    in_create_index_on = True
            elif in_create_index_on and tok.text == "(":
                in_create_index_on = False
        elif tok.text == ";":
            in_create_index_on = False

        if tok.kind not in ("word", "quoted_ident"):
            continue

        if tok.kind == "word":
            key = tok.text.lower()
        else:
            if tok.text.startswith('"') and tok.text.endswith('"'):
                key = tok.text[1:-1].replace('""', '"').lower()
            elif tok.text.startswith("`") and tok.text.endswith("`"):
                key = tok.text[1:-1].replace("``", "`").lower()
            elif tok.text.startswith("[") and tok.text.endswith("]"):
                key = tok.text[1:-1].replace("]]", "]").lower()
            else:
                continue

        replacement = lower_map.get(key)
        if replacement is None:
            continue

        prev_tok = tokens[code_indices[pos - 1]] if pos > 0 else None
        prev2_tok = tokens[code_indices[pos - 2]] if pos > 1 else None
        nxt_tok = tokens[code_indices[pos + 1]] if pos + 1 < len(code_indices) else None

        # Never rewrite `schema.tbl` or `alias.col` after a dot.
        if prev_tok is not None and prev_tok.text == ".":
            continue

        should_rewrite = False
        if nxt_tok is not None and nxt_tok.text == ".":
            # Qualified lookup `qualified_events.person_id`
            should_rewrite = True
        elif prev_tok is not None and prev_tok.kind == "word":
            prev_u = prev_tok.text.upper()
            if prev_u in _TABLE_CTX_PREV:
                should_rewrite = True
            elif prev_u == "EXISTS" and prev2_tok is not None and prev2_tok.text.upper() == "IF":
                should_rewrite = True
            elif prev_u == "ONLY" and prev2_tok is not None and prev2_tok.text.upper() == "FROM":
                should_rewrite = True
            elif prev_u == "ON" and in_create_index_on:
                should_rewrite = True
                in_create_index_on = False

        if should_rewrite:
            out[tok_idx] = replacement

    return "".join(out)
