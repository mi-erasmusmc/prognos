"""Token-aware constant date folding and zero-day interval simplification."""

from __future__ import annotations

import datetime

from prognos._sqlopt.dialects import dialect_spec
from prognos._sqlopt.lexer import Token, tokenize

__all__ = ["fold_constant_dates"]


def _unquote_string(tok: Token) -> str | None:
    if tok.kind != "string" or len(tok.text) < 2:
        return None
    return tok.text[1:-1].replace("''", "'")


def _try_int(tok: Token) -> int | None:
    if tok.kind != "number" or "." in tok.text:
        return None
    return int(tok.text)


def _match_to_char(code: list[Token], pos: int, expected_fmt: str) -> tuple[int, int] | None:
    """Match ``TO_CHAR(<int>, '<fmt>')`` at ``code[pos]``, returning ``(val, next_pos)``."""
    if pos + 5 >= len(code):
        return None
    if code[pos].kind != "word" or code[pos].text.upper() != "TO_CHAR":
        return None
    if code[pos + 1].text != "(":
        return None
    val = _try_int(code[pos + 2])
    if val is None or code[pos + 3].text != ",":
        return None
    fmt = _unquote_string(code[pos + 4])
    if fmt != expected_fmt or code[pos + 5].text != ")":
        return None
    return val, pos + 6


def _match_concat_dash(code: list[Token], pos: int) -> int | None:
    """Match ``|| '-' ||`` at ``code[pos]``, returning ``next_pos``."""
    if pos + 4 >= len(code):
        return None
    if code[pos].text != "|" or code[pos + 1].text != "|":
        return None
    if _unquote_string(code[pos + 2]) != "-":
        return None
    if code[pos + 3].text != "|" or code[pos + 4].text != "|":
        return None
    return pos + 5


def _match_pg_to_date(code: list[Token], pos: int) -> tuple[str, int, int] | None:
    """Match Circe's PostgreSQL ``TO_DATE(TO_CHAR(Y,'0000')||'-'||..., 'YYYY-MM-DD')``."""
    if pos + 20 >= len(code):
        return None
    if code[pos].kind != "word" or code[pos].text.upper() != "TO_DATE":
        return None
    if code[pos + 1].text != "(":
        return None

    res_y = _match_to_char(code, pos + 2, "0000")
    if res_y is None:
        return None
    year, p = res_y

    p2 = _match_concat_dash(code, p)
    if p2 is None:
        return None
    res_m = _match_to_char(code, p2, "00")
    if res_m is None:
        return None
    month, p3 = res_m

    p4 = _match_concat_dash(code, p3)
    if p4 is None:
        return None
    res_d = _match_to_char(code, p4, "00")
    if res_d is None:
        return None
    day, p5 = res_d

    if p5 + 2 >= len(code):
        return None
    if (
        code[p5].text != ","
        or _unquote_string(code[p5 + 1]) != "YYYY-MM-DD"
        or code[p5 + 2].text != ")"
    ):
        return None

    if not (1 <= year <= 9999):
        return None
    try:
        iso = datetime.date(year, month, day).isoformat()
    except ValueError:
        return None

    return f"DATE '{iso}'", pos + 1 + (p5 + 2 - pos), p5 + 3


def _match_zero_interval(code: list[Token], pos: int) -> int | None:
    """Match PG zero-day interval add/subtract: ``+ 0 * INTERVAL '1 day'``."""
    if pos + 4 >= len(code):
        return None
    if code[pos].text not in ("+", "-"):
        return None
    # Avoid touching binary `* + 0` malformed shapes; require a preceding operand token
    if pos == 0 or (
        code[pos - 1].kind not in ("word", "quoted_ident", "number") and code[pos - 1].text != ")"
    ):
        return None
    if code[pos + 1].kind != "number" or code[pos + 1].text != "0":
        return None
    if code[pos + 2].text != "*":
        return None
    if code[pos + 3].kind != "word" or code[pos + 3].text.upper() != "INTERVAL":
        return None
    unit = _unquote_string(code[pos + 4])
    if unit is None or unit.strip().lower() not in ("1 day", "1 days"):
        return None
    return pos + 5


def fold_constant_dates(sql: str, dialect: str) -> tuple[str, int]:
    """Replace literal ``TO_DATE(TO_CHAR(...))`` and zero-day PG intervals cleanly.

    Skips SQL Server completely (T-SQL rejects ``DATE 'YYYY-MM-DD'`` literals).
    Uses `prognos._sqlopt.lexer.tokenize` so comments and string literals are never modified.
    """
    spec = dialect_spec(dialect)
    if not spec.supports_date_literal or spec.name == "sqlserver":
        return sql, 0

    tokens = tokenize(sql)
    code = [tok for tok in tokens if tok.kind not in ("space", "line_comment", "block_comment")]
    if not code:
        return sql, 0

    replacements: list[tuple[int, int, str]] = []
    i = 0
    folds = 0
    n = len(code)
    while i < n:
        matched_date = _match_pg_to_date(code, i)
        if matched_date is not None:
            literal_sql, _, next_i = matched_date
            replacements.append((code[i].start, code[next_i - 1].end, literal_sql))
            folds += 1
            i = next_i
            continue

        zero_end = _match_zero_interval(code, i)
        if zero_end is not None:
            replacements.append((code[i].start, code[zero_end - 1].end, ""))
            folds += 1
            i = zero_end
            continue

        i += 1

    if not replacements:
        return sql, 0

    out: list[str] = []
    cursor = 0
    for start, end, rep in replacements:
        out.append(sql[cursor:start])
        out.append(rep)
        cursor = end
    out.append(sql[cursor:])
    return "".join(out), folds
