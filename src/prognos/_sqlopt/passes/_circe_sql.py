"""Shared pure-stdlib token and Circe SQL helpers for Phase 2 structural passes."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from prognos._sqlopt.dialects import DialectSpec
from prognos._sqlopt.lexer import (
    Token,
    classify_statement,
    extract_created_tables,
    tokenize,
)

__all__ = [
    "RuleStepMeta",
    "UnwrappedStmt",
    "circe_create_scratch_sql",
    "circe_drop_scratch_sql",
    "circe_logical_name",
    "circe_scratch_ref",
    "code_tokens",
    "created_logical_target",
    "match_keyword_seq",
    "match_paren_span",
    "normalize_tokens",
    "parse_circe_dict",
    "read_table_ref_at",
    "replace_spans",
    "replace_table_ref_tokens",
    "rewrap_statement_body",
    "split_top_level_union_all",
    "statement_cleanup_target",
    "statements_touch_stats",
    "unquoted_lower_parts",
    "unwrap_statement_body",
]

_NON_CODE_KINDS = frozenset({"space", "line_comment", "block_comment"})
_TABLE_CTX_PREV = frozenset({"FROM", "JOIN", "INTO", "TABLE", "ANALYZE", "TRUNCATE", "UPDATE"})
_STATS_TABLES = frozenset(
    {
        "inclusion_rules",
        "cohort_inclusion_result",
        "cohort_inclusion_stats",
        "cohort_summary_stats",
    }
)


@dataclass(frozen=True, slots=True)
class RuleStepMeta:
    """Link between a compiled rule statement index and its Circe rule JSON metadata."""

    orig_rule_idx: int
    prev_events_ref: str
    out_table_ref: str
    is_progressive: bool


def code_tokens(sql: str) -> list[Token]:
    """Return non-whitespace, non-comment tokens from ``sql``."""
    return [tok for tok in tokenize(sql) if tok.kind not in _NON_CODE_KINDS]


def match_paren_span(code: Sequence[Token], open_idx: int) -> int | None:
    """Return the matching ``)`` index in ``code`` for ``code[open_idx] == '('``."""
    if open_idx < 0 or open_idx >= len(code) or code[open_idx].text != "(":
        return None
    depth = 0
    for idx in range(open_idx, len(code)):
        txt = code[idx].text
        if txt == "(":
            depth += 1
        elif txt == ")":
            depth -= 1
            if depth == 0:
                return idx
    return None


def match_keyword_seq(code: Sequence[Token], idx: int, *words: str) -> int | None:
    """Match consecutive word tokens case-insensitively and return ``idx + len(words)``."""
    if idx + len(words) > len(code):
        return None
    for offset, expected in enumerate(words):
        tok = code[idx + offset]
        if tok.kind != "word" or tok.text.upper() != expected:
            return None
    return idx + len(words)


def read_table_ref_at(
    code: Sequence[Token], start: int, sql: str | None = None
) -> tuple[str, int] | None:
    """Read a possibly dotted SQL table reference starting at ``code[start]``."""
    if start >= len(code) or code[start].kind not in ("word", "quoted_ident"):
        return None
    idx = start + 1
    while (
        idx + 1 < len(code)
        and code[idx].text == "."
        and code[idx + 1].kind in ("word", "quoted_ident")
    ):
        idx += 2
    if sql is not None:
        return sql[code[start].start : code[idx - 1].end], idx
    return "".join(tok.text for tok in code[start:idx]), idx


def unquoted_lower_parts(spec: DialectSpec, ref: str) -> tuple[str, ...]:
    """Return lowercased unquoted path segments for a table reference."""
    return tuple(part.lower() for part in spec.unquote_ref(ref))


def normalize_tokens(code: Sequence[Token]) -> tuple[str, ...]:
    """Normalize code tokens for structural equality comparison across whitespace/case."""
    out: list[str] = []
    for tok in code:
        if tok.kind in ("string", "dollar_string", "number"):
            out.append(tok.text)
        else:
            out.append(tok.text.lower())
    return tuple(out)


def replace_spans(sql: str, edits: Sequence[tuple[int, int, str]]) -> str:
    """Apply sorted non-overlapping ``(start, end, replacement)`` edits to ``sql``."""
    if not edits:
        return sql
    ordered = sorted(edits, key=lambda item: (item[0], item[1]))
    parts: list[str] = []
    cursor = 0
    for start, end, rep in ordered:
        if start < cursor or end < start:
            raise ValueError(f"Overlapping or invalid edit span ({start}, {end}) after {cursor}")
        parts.append(sql[cursor:start])
        parts.append(rep)
        cursor = end
    parts.append(sql[cursor:])
    return "".join(parts)


def replace_table_ref_tokens(
    sql: str,
    spec: DialectSpec,
    target_parts_lower: tuple[str, ...],
    replacement: str,
) -> str:
    """Replace references matching ``target_parts_lower``, ignoring strings and comments."""
    if not target_parts_lower:
        return sql
    code = code_tokens(sql)
    edits: list[tuple[int, int, str]] = []
    in_create_index_on = False
    n = len(code)
    i = 0
    while i < n:
        tok = code[i]
        if tok.kind == "word":
            upper = tok.text.upper()
            if upper == "CREATE" and i + 1 < n:
                nxt = code[i + 1]
                if nxt.kind == "word" and nxt.text.upper() in ("INDEX", "UNIQUE"):
                    in_create_index_on = True
            elif in_create_index_on and tok.text == "(":
                in_create_index_on = False
        elif tok.text in (";", "(") and in_create_index_on:
            in_create_index_on = False

        if tok.kind not in ("word", "quoted_ident"):
            i += 1
            continue

        prev_tok = code[i - 1] if i > 0 else None
        prev2_tok = code[i - 2] if i > 1 else None
        if prev_tok is not None and prev_tok.text == ".":
            i += 1
            continue

        read = read_table_ref_at(code, i, sql)
        if read is None:
            i += 1
            continue
        ref_text, next_i = read
        nxt_after = code[next_i] if next_i < n else None

        in_table_ctx = False
        if prev_tok is not None and prev_tok.kind == "word":
            prev_u = prev_tok.text.upper()
            if prev_u in _TABLE_CTX_PREV:
                in_table_ctx = True
            elif prev_u == "EXISTS" and prev2_tok is not None and prev2_tok.text.upper() == "IF":
                in_table_ctx = True
            elif prev_u == "ONLY" and prev2_tok is not None and prev2_tok.text.upper() == "FROM":
                in_table_ctx = True
            elif prev_u == "ON" and in_create_index_on:
                in_table_ctx = True
                in_create_index_on = False
        if not in_table_ctx and len(target_parts_lower) == 1:
            if nxt_after is not None and nxt_after.text == ".":
                in_table_ctx = True

        if in_table_ctx and unquoted_lower_parts(spec, ref_text) == target_parts_lower:
            edits.append((code[i].start, code[next_i - 1].end, replacement))
            i = next_i
            continue

        i += 1

    return replace_spans(sql, edits)


def split_top_level_union_all(sql: str) -> list[str] | None:
    """Split ``sql`` on parenthesis-depth-0 ``UNION ALL`` boundaries."""
    code = code_tokens(sql)
    depth = 0
    seg_start = 0
    parts: list[str] = []
    n = len(code)
    i = 0
    while i < n:
        txt = code[i].text
        if txt == "(":
            depth += 1
        elif txt == ")":
            depth -= 1
            if depth < 0:
                return None
        elif (
            depth == 0
            and i + 1 < n
            and code[i].kind == "word"
            and code[i].text.upper() == "UNION"
            and code[i + 1].kind == "word"
            and code[i + 1].text.upper() == "ALL"
        ):
            parts.append(sql[seg_start : code[i].start])
            if i + 2 < n:
                seg_start = code[i + 2].start
            else:
                return None
            i += 2
            continue
        i += 1
    if depth != 0:
        return None
    parts.append(sql[seg_start:])
    return parts


def circe_logical_name(
    raw_name: str, dialect: str, *, databricks_session_id: str | None = None
) -> str:
    """Strip dialect scratch prefixes (SQL Server ``#``, Databricks ``session_id``)."""
    name = raw_name
    if dialect == "sqlserver" and name.startswith("#"):
        name = name[1:]
    elif (
        dialect == "databricks" and databricks_session_id and name.startswith(databricks_session_id)
    ):
        name = name[len(databricks_session_id) :]
    return name


def created_logical_target(
    stmt: str,
    spec: DialectSpec,
    *,
    work_schema: str | None = None,
    databricks_session_id: str | None = None,
) -> tuple[str, str] | None:
    """Return ``(created_ref, logical_name)`` if ``stmt`` creates a Circe scratch table."""
    refs = extract_created_tables(
        stmt,
        dialect=spec.name,
        temp_emulation_schema=work_schema if not spec.has_temporary_tables else None,
        session_id=databricks_session_id,
    )
    if not refs:
        return None
    ref = refs[0]
    raw_name = spec.unquote_ref(ref)[-1]
    return ref, circe_logical_name(raw_name, spec.name, databricks_session_id=databricks_session_id)


def statement_cleanup_target(
    stmt: str,
    spec: DialectSpec,
    *,
    databricks_session_id: str | None = None,
) -> tuple[str, str] | None:
    """Return ``(kind, logical_name)`` for ``ANALYZE``/``TRUNCATE``/``DELETE``/``DROP`` stmts."""
    info = classify_statement(stmt)
    if info.kind not in ("analyze", "truncate", "delete", "drop") or info.target_ref is None:
        return None
    raw_name = spec.unquote_ref(info.target_ref)[-1]
    logical = circe_logical_name(raw_name, spec.name, databricks_session_id=databricks_session_id)
    return info.kind, logical


def circe_scratch_ref(
    spec: DialectSpec,
    logical: str,
    *,
    work_schema: str | None = None,
    databricks_session_id: str | None = None,
) -> str:
    """Return the SQL reference for a logical Circe temp/scratch table."""
    if spec.name in ("postgresql", "duckdb"):
        return logical
    if spec.name == "sqlserver":
        return spec.temp_table_ref(logical)
    phys = f"{databricks_session_id or ''}{logical}"
    if work_schema is not None:
        return spec.temp_table_ref(phys, work_schema=work_schema)
    return spec.quote(phys)


def circe_create_scratch_sql(
    spec: DialectSpec,
    logical: str,
    select_sql: str,
    *,
    work_schema: str | None = None,
    databricks_session_id: str | None = None,
) -> str:
    """Build a ``CREATE TEMP`` / ``SELECT INTO`` / Delta ``CREATE TABLE`` for a Circe step."""
    if spec.name in ("postgresql", "duckdb"):
        return f"CREATE TEMP TABLE {logical} AS\n{select_sql}"
    if spec.name == "sqlserver":
        return spec.create_temp_table_sql(logical, select_sql)
    phys = f"{databricks_session_id or ''}{logical}"
    if work_schema is not None:
        return spec.create_scratch_table_sql(phys, select_sql, work_schema=work_schema)
    return f"CREATE TABLE {spec.quote(phys)} AS\n{select_sql}"


def circe_drop_scratch_sql(
    spec: DialectSpec,
    logical: str,
    *,
    work_schema: str | None = None,
    databricks_session_id: str | None = None,
) -> str:
    """Build an intermediate ``DROP TABLE IF EXISTS`` compatible with PG UNLOGGED rewriting."""
    if spec.name == "postgresql":
        # Bare name lets rewrite_table_refs promote to UNLOGGED ref when enabled.
        return f"DROP TABLE IF EXISTS {logical}"
    if spec.name == "duckdb":
        return spec.drop_temp_table_sql(logical)
    if spec.name == "sqlserver":
        return spec.drop_temp_table_sql(logical)
    phys = f"{databricks_session_id or ''}{logical}"
    if work_schema is not None:
        return spec.drop_scratch_table_sql(phys, work_schema=work_schema)
    return f"DROP TABLE IF EXISTS {spec.quote(phys)}"


def parse_circe_dict(definition_json: str | None) -> dict[str, object] | None:
    """Parse ``definition_json`` into a JSON object dict or ``None``."""
    if not definition_json:
        return None
    try:
        parsed = json.loads(definition_json)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def statements_touch_stats(
    statements: Sequence[str],
    spec: DialectSpec,
    *,
    databricks_session_id: str | None = None,
) -> bool:
    """Return ``True`` when any statement references Circe inclusion summary/stats tables."""
    for stmt in statements:
        for tok in code_tokens(stmt):
            if tok.kind not in ("word", "quoted_ident"):
                continue
            raw = unquoted_lower_parts(spec, tok.text)[-1]
            logical = circe_logical_name(
                raw, spec.name, databricks_session_id=databricks_session_id
            ).lower()
            if logical in _STATS_TABLES:
                return True
    return False


@dataclass(frozen=True, slots=True)
class UnwrappedStmt:
    """Decomposed CTAS or T-SQL ``SELECT <cols> INTO <ref> FROM ( <body> )`` statement."""

    kind: str  # "ctas" or "select_into"
    header_or_ref: str
    select_prefix: str
    body: str


def unwrap_statement_body(stmt: str, spec: DialectSpec) -> UnwrappedStmt | None:
    """Split a Circe scratch-create SQL statement into an `UnwrappedStmt`."""
    code = code_tokens(stmt)
    if not code:
        return None
    first = code[0].text.upper() if code[0].kind == "word" else ""

    if first == "CREATE":
        for tok in code[:16]:
            if tok.kind == "word" and tok.text.upper() == "AS":
                return UnwrappedStmt("ctas", stmt[: tok.end], "", stmt[tok.end :].lstrip())
            if tok.text == "(":
                return None
        return None

    if spec.name == "sqlserver" and first == "SELECT":
        depth = 0
        into_idx: int | None = None
        from_idx: int | None = None
        for idx, tok in enumerate(code):
            if tok.text == "(":
                depth += 1
            elif tok.text == ")":
                depth -= 1
            elif depth == 0 and tok.kind == "word":
                up = tok.text.upper()
                if up == "INTO" and into_idx is None:
                    into_idx = idx
                elif up == "FROM" and into_idx is not None:
                    from_idx = idx
                    break
        if into_idx is None or from_idx is None or from_idx + 1 >= len(code):
            return None
        ref_read = read_table_ref_at(code, into_idx + 1, stmt)
        if ref_read is None:
            return None
        target_ref, _ = ref_read
        if code[from_idx + 1].text != "(":
            return None
        close_idx = match_paren_span(code, from_idx + 1)
        if close_idx is None:
            return None
        inner = stmt[code[from_idx + 1].end : code[close_idx].start].strip()
        select_prefix = stmt[: code[into_idx].start].strip()
        return UnwrappedStmt("select_into", target_ref, select_prefix, inner)

    return None


def rewrap_statement_body(
    unwrapped: UnwrappedStmt,
    new_body: str,
    *,
    collapsed: bool = False,
) -> str:
    """Re-wrap ``new_body`` preserving original CTAS header or SQL Server ``SELECT ... INTO``."""
    if unwrapped.kind == "ctas":
        return f"{unwrapped.header_or_ref}\n{new_body}"
    prefix = "SELECT *" if collapsed else unwrapped.select_prefix
    return f"{prefix}\nINTO {unwrapped.header_or_ref}\nFROM (\n{new_body}\n) AS _prognos_src"
