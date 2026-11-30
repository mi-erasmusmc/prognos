"""Databricks / Spark SQL pass converting single-consumer Delta CTAS to ``TEMPORARY VIEW``s.

On Databricks SQL, every ``CREATE TABLE ... USING DELTA AS ...`` plus ``DROP TABLE`` incurs
Delta transaction log commits, object-store Parquet writes, and Unity Catalog / metastore
round-trips. Replacing single-consumer, unmutated intermediate CTAS statements with
unqualified session-scoped ``CREATE OR REPLACE TEMPORARY VIEW``s eliminates that Delta I/O
while preserving exact query semantics and letting Catalyst / Photon fuse adjacent stages.

Multi-consumer tables (such as ``Codesets``, ``primary_events``, factored criteria tables, or
``included_events`` joined twice by ``cohort_rows``), mutated tables, target tables, and
checkpoints beyond ``max_view_chain_depth`` stay materialized as Delta tables, with redundant
preceding ``DROP TABLE IF EXISTS`` fused into atomic ``CREATE OR REPLACE TABLE``.

Because Spark ``TEMPORARY VIEW``s are lazy, any ``DROP TABLE`` or ``DROP VIEW`` of a view or
its upstream dependencies that originally appeared before the view's transitive materialized
consumer is deferred until immediately after that materialized consumer executes.
"""

from __future__ import annotations

from collections.abc import Sequence

from prognos._sqlopt.dialects import DialectSpec
from prognos._sqlopt.lexer import Token, classify_statement
from prognos._sqlopt.passes._circe_sql import (
    code_tokens,
    match_keyword_seq,
    match_paren_span,
    read_table_ref_at,
    replace_spans,
    unquoted_lower_parts,
)

__all__ = ["apply_databricks_temp_views"]

_DEFAULT_MAX_VIEW_CHAIN_DEPTH = 4
_TABLE_CTX_PREV = frozenset({"FROM", "JOIN", "INTO", "TABLE", "ANALYZE", "TRUNCATE", "UPDATE"})
_MUTATING_FIRST = frozenset({"INSERT", "DELETE", "UPDATE", "MERGE", "ALTER"})
_MUTATING_KINDS = frozenset(
    {
        "insert",
        "delete",
        "create_table",
        "create_temp",
        "create_unlogged",
        "create_temp_view",
        "create_view",
    }
)


def _parse_ctas_header(
    sql: str,
) -> tuple[str, int, int, bool, bool, str] | None:
    """Parse ``CREATE [OR REPLACE] TABLE [IF NOT EXISTS] <ref> [USING ...] AS <body>``.

    Returns ``(target_ref, create_start, table_end, has_or_replace, has_if_not_exists, body)``
    or ``None`` when ``sql`` is not a plain Delta/table CTAS.
    """
    code = code_tokens(sql)
    n = len(code)
    if n < 5:
        return None
    if code[0].kind != "word" or code[0].text.upper() != "CREATE":
        return None

    idx = 1
    has_or_replace = False
    after_or = match_keyword_seq(code, idx, "OR", "REPLACE")
    if after_or is not None:
        has_or_replace = True
        idx = after_or

    # Never touch CREATE TEMP / TEMPORARY / UNLOGGED / VIEW statements here.
    if idx >= n or code[idx].kind != "word" or code[idx].text.upper() != "TABLE":
        return None
    table_tok = code[idx]
    idx += 1

    has_if_not_exists = False
    after_ine = match_keyword_seq(code, idx, "IF", "NOT", "EXISTS")
    if after_ine is not None:
        has_if_not_exists = True
        idx = after_ine

    ref_read = read_table_ref_at(code, idx, sql)
    if ref_read is None:
        return None
    target_ref, idx = ref_read

    # Skip optional Spark CTAS clauses before AS: USING <fmt>, TBLPROPERTIES (...), COMMENT '...'.
    while idx < n:
        tok = code[idx]
        if tok.kind == "word":
            up = tok.text.upper()
            if up == "AS":
                if idx + 1 >= n:
                    return None
                body = sql[tok.end :].lstrip()
                if not body:
                    return None
                return (
                    target_ref,
                    code[0].start,
                    table_tok.end,
                    has_or_replace,
                    has_if_not_exists,
                    body,
                )
            if up == "USING" and idx + 1 < n and code[idx + 1].kind in ("word", "quoted_ident"):
                idx += 2
                continue
            if up == "TBLPROPERTIES" and idx + 1 < n and code[idx + 1].text == "(":
                close_i = match_paren_span(code, idx + 1)
                if close_i is None:
                    return None
                idx = close_i + 1
                continue
            if up == "COMMENT" and idx + 1 < n and code[idx + 1].kind == "string":
                idx += 2
                continue
        # Column-definition DDL `CREATE TABLE x (col INT)` or unsupported clause -> not CTAS.
        return None
    return None


def _count_ref_occurrences(
    sql: str,
    spec: DialectSpec,
    target_parts: tuple[str, ...],
) -> tuple[int, bool]:
    """Return ``(occurrences, has_ambiguous_bare_ref)`` for ``target_parts`` in ``sql``."""
    code = code_tokens(sql)
    n = len(code)
    bare_lower = target_parts[-1]
    occurrences = 0
    ambiguous = False
    i = 0
    while i < n:
        tok = code[i]
        if tok.kind not in ("word", "quoted_ident"):
            i += 1
            continue
        prev = code[i - 1] if i > 0 else None
        if prev is not None and prev.text == ".":
            i += 1
            continue
        read = read_table_ref_at(code, i, sql)
        if read is None:
            i += 1
            continue
        ref_text, next_i = read
        parts = unquoted_lower_parts(spec, ref_text)
        if parts == target_parts:
            occurrences += 1
            i = next_i
            continue
        if len(parts) == len(target_parts) + 1 and parts[:-1] == target_parts:
            occurrences += 1
            i = next_i
            continue
        if len(target_parts) > 1 and len(parts) == 1 and parts[0] == bare_lower:
            prev_u = prev.text.upper() if prev is not None and prev.kind == "word" else ""
            if prev_u in _TABLE_CTX_PREV:
                ambiguous = True
        i = next_i
    return occurrences, ambiguous


def _replace_qualified_ref(
    sql: str,
    spec: DialectSpec,
    target_parts: tuple[str, ...],
    replacement: str,
) -> str:
    """Replace ``target_parts`` (table refs and ``<ref>.col`` prefixes) with ``replacement``."""
    code = code_tokens(sql)
    n = len(code)
    edits: list[tuple[int, int, str]] = []
    target_len = len(target_parts)
    i = 0
    while i < n:
        tok = code[i]
        if tok.kind not in ("word", "quoted_ident"):
            i += 1
            continue
        prev = code[i - 1] if i > 0 else None
        if prev is not None and prev.text == ".":
            i += 1
            continue
        read = read_table_ref_at(code, i, sql)
        if read is None:
            i += 1
            continue
        ref_text, next_i = read
        parts = unquoted_lower_parts(spec, ref_text)
        if parts == target_parts:
            edits.append((code[i].start, code[next_i - 1].end, replacement))
            i = next_i
            continue
        if len(parts) == target_len + 1 and parts[:-1] == target_parts:
            # Replace only the `<schema>.<table>` prefix, leaving `.col` untouched.
            prefix_last_tok: Token = code[i + 2 * (target_len - 1)]
            edits.append((code[i].start, prefix_last_tok.end, replacement))
            i = next_i
            continue
        i = next_i
    return replace_spans(sql, edits)


def _referenced_table_parts(sql: str, spec: DialectSpec) -> set[tuple[str, ...]]:
    """Return all table/view references appearing in table context inside ``sql``."""
    code = code_tokens(sql)
    n = len(code)
    refs: set[tuple[str, ...]] = set()
    i = 0
    while i < n:
        tok = code[i]
        if tok.kind not in ("word", "quoted_ident"):
            i += 1
            continue
        prev = code[i - 1] if i > 0 else None
        if prev is not None and prev.text == ".":
            i += 1
            continue
        read = read_table_ref_at(code, i, sql)
        if read is None:
            i += 1
            continue
        ref_text, next_i = read
        prev_u = prev.text.upper() if prev is not None and prev.kind == "word" else ""
        if prev_u in ("FROM", "JOIN"):
            refs.add(unquoted_lower_parts(spec, ref_text))
        i = next_i
    return refs


def _referenced_view_depth(
    sql: str,
    spec: DialectSpec,
    view_depths: dict[str, int],
) -> int:
    """Return the maximum chain depth among already-converted temp views referenced by ``sql``."""
    if not view_depths:
        return 0
    code = code_tokens(sql)
    n = len(code)
    max_depth = 0
    i = 0
    while i < n:
        tok = code[i]
        if tok.kind not in ("word", "quoted_ident"):
            i += 1
            continue
        prev = code[i - 1] if i > 0 else None
        if prev is not None and prev.text == ".":
            i += 1
            continue
        read = read_table_ref_at(code, i, sql)
        if read is None:
            i += 1
            continue
        ref_text, next_i = read
        parts = unquoted_lower_parts(spec, ref_text)
        if len(parts) == 1:
            d = view_depths.get(parts[0], 0)
            if d > max_depth:
                max_depth = d
        i = next_i
    return max_depth


def _is_drop_of(stmt: str, spec: DialectSpec, target_parts: tuple[str, ...]) -> bool:
    info = classify_statement(stmt)
    return (
        info.kind == "drop"
        and info.target_ref is not None
        and unquoted_lower_parts(spec, info.target_ref) == target_parts
    )


def _find_preceding_drop(
    working: Sequence[str | None],
    create_idx: int,
    spec: DialectSpec,
    ref_parts: tuple[str, ...],
) -> int | None:
    """Find an earlier ``DROP TABLE [IF EXISTS] <ref>`` with no intervening use of ``ref``."""
    for p in range(create_idx - 1, -1, -1):
        prev_stmt = working[p]
        if prev_stmt is None:
            continue
        if _is_drop_of(prev_stmt, spec, ref_parts):
            return p
        occ, _ = _count_ref_occurrences(prev_stmt, spec, ref_parts)
        if occ > 0:
            return None
    return None


def _statement_mutates_any(
    stmt: str,
    spec: DialectSpec,
    refs: set[tuple[str, ...]],
) -> bool:
    """Return whether ``stmt`` mutates or recreates any table/view in ``refs``."""
    if not refs:
        return False
    info = classify_statement(stmt)
    if info.kind in _MUTATING_KINDS and info.target_ref is not None:
        if unquoted_lower_parts(spec, info.target_ref) in refs:
            return True
    code = code_tokens(stmt)
    first_word = code[0].text.upper() if code and code[0].kind == "word" else ""
    if first_word in ("UPDATE", "MERGE", "ALTER", "TRUNCATE"):
        for ref_parts in refs:
            occ, _ = _count_ref_occurrences(stmt, spec, ref_parts)
            if occ > 0:
                return True
    return False


def _defer_premature_drops(
    statements: list[str],
    spec: DialectSpec,
    converted_views: set[str],
) -> list[str]:
    """Ensure every temp view and its upstream dependencies stay alive until evaluated.

    Spark ``TEMPORARY VIEW``s execute lazily inside their transitive materialized consumer
    (``CREATE TABLE`` / ``INSERT INTO`` / etc.). If a ``DROP TABLE`` or ``DROP VIEW`` for a
    view or any table/view it reads appears before that materialized consumer, move the
    ``DROP`` statement to immediately after the materialized consumer.
    """
    if not converted_views:
        return statements

    n = len(statements)
    infos = [classify_statement(s) for s in statements]

    # Map each converted temp view (bare lower name) -> creation index and its body deps.
    view_create: dict[str, int] = {}
    view_deps: dict[str, set[tuple[str, ...]]] = {}
    for idx, (stmt, info) in enumerate(zip(statements, infos, strict=True)):
        if info.kind == "create_temp_view" and info.target_ref is not None:
            vname = unquoted_lower_parts(spec, info.target_ref)[-1]
            if vname in converted_views:
                view_create[vname] = idx
                view_deps[vname] = _referenced_table_parts(stmt, spec)

    if not view_create:
        return statements

    # Find each view's consumer index (first non-drop/truncate/analyze reader after create).
    view_consumer: dict[str, int | None] = {}
    for vname, c_idx in view_create.items():
        vparts = (vname,)
        consumer: int | None = None
        for k in range(c_idx + 1, n):
            info_k = infos[k]
            if (
                info_k.kind in ("drop", "drop_view", "truncate", "analyze")
                and info_k.target_ref is not None
                and unquoted_lower_parts(spec, info_k.target_ref) == vparts
            ):
                continue
            occ, _ = _count_ref_occurrences(statements[k], spec, vparts)
            if occ > 0:
                consumer = k
                break
        view_consumer[vname] = consumer

    # Compute transitive materialized evaluation index for each view (acyclic by index order).
    eval_cache: dict[str, int] = {}

    def _eval_idx(vname: str) -> int:
        cached = eval_cache.get(vname)
        if cached is not None:
            return cached
        cons = view_consumer.get(vname)
        if cons is None:
            res = view_create[vname]
        else:
            cons_info = infos[cons]
            if cons_info.kind == "create_temp_view" and cons_info.target_ref is not None:
                cons_vname = unquoted_lower_parts(spec, cons_info.target_ref)[-1]
                res = _eval_idx(cons_vname) if cons_vname in view_create else cons
            else:
                res = cons
        eval_cache[vname] = res
        return res

    # Compute required alive-until index for every view and every upstream dependency.
    keep_until: dict[tuple[str, ...], int] = {}
    for vname, c_idx in view_create.items():
        ev = _eval_idx(vname)
        if ev <= c_idx:
            continue
        vparts = (vname,)
        if ev > keep_until.get(vparts, -1):
            keep_until[vparts] = ev
        for dep in view_deps[vname]:
            if ev > keep_until.get(dep, -1):
                keep_until[dep] = ev

    if not keep_until:
        return statements

    # Relocate any DROP TABLE / DROP VIEW appearing before its keep_until index.
    deferred_after: dict[int, list[str]] = {}
    removed_indices: set[int] = set()
    for idx, (stmt, info) in enumerate(zip(statements, infos, strict=True)):
        if info.kind not in ("drop", "drop_view") or info.target_ref is None:
            continue
        ref_parts = unquoted_lower_parts(spec, info.target_ref)
        req = keep_until.get(ref_parts, -1)
        if req > idx:
            removed_indices.add(idx)
            deferred_after.setdefault(req, []).append(stmt)

    if not removed_indices:
        return statements

    rebuilt: list[str] = []
    for idx, stmt in enumerate(statements):
        if idx not in removed_indices:
            rebuilt.append(stmt)
        if idx in deferred_after:
            rebuilt.extend(deferred_after[idx])
    return rebuilt


def apply_databricks_temp_views(
    statements: Sequence[str],
    spec: DialectSpec,
    *,
    target_table: str | None = None,
    max_view_chain_depth: int = _DEFAULT_MAX_VIEW_CHAIN_DEPTH,
) -> tuple[list[str], int, int]:
    """Convert eligible single-consumer Databricks Delta CTAS statements to ``TEMPORARY VIEW``s.

    Also fuses ``DROP TABLE IF EXISTS X; CREATE TABLE X ... AS ...`` into atomic
    ``CREATE OR REPLACE TABLE X ... AS ...`` for intermediate Delta tables that stay
    materialized, and defers any premature ``DROP`` of a view or its dependencies until
    after the view's transitive materialized consumer runs.

    Returns ``(rewritten_statements, n_views_created, n_replace_fused)``.
    """
    if spec.name != "databricks" or not statements:
        return list(statements), 0, 0

    target_parts = unquoted_lower_parts(spec, target_table) if target_table is not None else None
    working: list[str | None] = list(statements)
    view_depths: dict[str, int] = {}
    converted_views: set[str] = set()
    views_created = 0
    replace_fused = 0

    for i in range(len(working)):
        stmt = working[i]
        if stmt is None:
            continue
        parsed = _parse_ctas_header(stmt)
        if parsed is None:
            continue
        ref, create_start, table_end, has_or_replace, has_if_not_exists, body = parsed
        ref_parts = unquoted_lower_parts(spec, ref)
        if target_parts is not None and ref_parts == target_parts:
            continue
        bare_raw = spec.unquote_ref(ref)[-1]
        bare_lower = bare_raw.lower()
        bare_quoted = spec.quote(bare_raw)

        pre_drop_idx = _find_preceding_drop(working, i, spec, ref_parts)
        body_deps = _referenced_table_parts(body, spec)

        # Inspect all subsequent statements for mutations, dep mutations, and read count.
        mutated = False
        ambiguous = False
        dep_mutated_before_last_use = False
        read_occurrences = 0
        last_read_idx = -1
        for k in range(i + 1, len(working)):
            later = working[k]
            if later is None:
                continue
            info_k = classify_statement(later)
            same_target = (
                info_k.target_ref is not None
                and unquoted_lower_parts(spec, info_k.target_ref) == ref_parts
            )
            if same_target and info_k.kind in ("drop", "truncate", "analyze"):
                continue
            if same_target and info_k.kind in _MUTATING_KINDS:
                mutated = True
                break
            later_code = code_tokens(later)
            first_word = (
                later_code[0].text.upper() if later_code and later_code[0].kind == "word" else ""
            )
            occ, amb = _count_ref_occurrences(later, spec, ref_parts)
            if amb:
                ambiguous = True
                break
            if occ > 0:
                if first_word in _MUTATING_FIRST and same_target:
                    mutated = True
                    break
                if first_word in ("UPDATE", "MERGE", "ALTER"):
                    mutated = True
                    break
                read_occurrences += occ
                last_read_idx = k

        if not mutated and not ambiguous and read_occurrences == 1 and body_deps:
            # Ensure no upstream dependency is mutated/recreated anywhere after statement i
            # (lazy evaluation may defer reading body_deps past last_read_idx).
            for k in range(i + 1, len(working)):
                later = working[k]
                if later is not None and _statement_mutates_any(later, spec, body_deps):
                    dep_mutated_before_last_use = True
                    break
        del last_read_idx

        upstream_depth = _referenced_view_depth(body, spec, view_depths)
        can_be_view = (
            not mutated
            and not ambiguous
            and not dep_mutated_before_last_use
            and read_occurrences <= 1
            and upstream_depth < max_view_chain_depth
            and bare_lower not in view_depths
        )

        if can_be_view:
            working[i] = f"CREATE OR REPLACE TEMPORARY VIEW {bare_quoted} AS\n{body}"
            if pre_drop_idx is not None:
                working[pre_drop_idx] = None
            view_depths[bare_lower] = upstream_depth + 1
            converted_views.add(bare_lower)
            views_created += 1

            for k in range(i + 1, len(working)):
                later = working[k]
                if later is None:
                    continue
                info_k = classify_statement(later)
                same_target = (
                    info_k.target_ref is not None
                    and unquoted_lower_parts(spec, info_k.target_ref) == ref_parts
                )
                if same_target and info_k.kind in ("truncate", "analyze"):
                    working[k] = None
                elif same_target and info_k.kind == "drop":
                    working[k] = spec.drop_view_ref_sql(bare_quoted)
                else:
                    working[k] = _replace_qualified_ref(later, spec, ref_parts, bare_quoted)
        elif pre_drop_idx is not None and not has_if_not_exists:
            # Keep as materialized Delta table, but fuse pre-DROP into CREATE OR REPLACE TABLE.
            working[pre_drop_idx] = None
            if not has_or_replace:
                working[i] = stmt[:create_start] + "CREATE OR REPLACE TABLE" + stmt[table_end:]
            replace_fused += 1

    compacted = [s for s in working if s is not None]
    safe = _defer_premature_drops(compacted, spec, converted_views)
    return safe, views_created, replace_fused
