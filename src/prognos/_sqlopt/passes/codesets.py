"""Single-connection consolidated Circe ``Codesets`` resolution preserving Circe semantics."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from prognos._sqlopt.dialects import DialectSpec

__all__ = [
    "ConceptSetItemSpec",
    "ConceptSetSpec",
    "build_consolidated_codesets_sql",
    "parse_circe_concept_sets",
]


@dataclass(frozen=True, slots=True)
class ConceptSetItemSpec:
    """One item inside a Circe ``ConceptSet`` expression."""

    concept_id: int
    is_excluded: bool
    include_descendants: bool
    include_mapped: bool


@dataclass(frozen=True, slots=True)
class ConceptSetSpec:
    """One named/numbered Circe ``ConceptSet`` entry from cohort JSON."""

    codeset_id: int
    items: tuple[ConceptSetItemSpec, ...]


def parse_circe_concept_sets(definition_json: str) -> list[ConceptSetSpec] | None:
    """Extract ``ConceptSets`` from Circe JSON via stdlib ``json`` (no ``circe`` import).

    Returns ``None`` when ``ConceptSets`` is absent, empty, malformed, or contains
    duplicate codeset IDs so callers can fall back cleanly to baseline Circe SQL.
    """
    try:
        parsed = json.loads(definition_json)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    raw_sets = parsed.get("ConceptSets")
    if not isinstance(raw_sets, list) or not raw_sets:
        return None

    specs: list[ConceptSetSpec] = []
    seen_ids: set[int] = set()
    for entry in raw_sets:
        if not isinstance(entry, dict):
            return None
        raw_id = entry.get("id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int):
            return None
        if raw_id in seen_ids:
            return None
        seen_ids.add(raw_id)

        expr = entry.get("expression")
        if not isinstance(expr, dict):
            return None
        raw_items = expr.get("items")
        if raw_items is None:
            raw_items = []
        if not isinstance(raw_items, list):
            return None

        items: list[ConceptSetItemSpec] = []
        for item in raw_items:
            if not isinstance(item, dict):
                return None
            concept = item.get("concept")
            if not isinstance(concept, dict):
                continue
            cid = concept.get("CONCEPT_ID")
            if cid is None:
                continue
            if isinstance(cid, bool) or not isinstance(cid, int):
                return None
            items.append(
                ConceptSetItemSpec(
                    concept_id=int(cid),
                    is_excluded=bool(item.get("isExcluded", False)),
                    include_descendants=bool(item.get("includeDescendants", False)),
                    include_mapped=bool(item.get("includeMapped", False)),
                )
            )
        specs.append(ConceptSetSpec(codeset_id=int(raw_id), items=tuple(items)))

    return specs


def _seed_rows_from_specs(
    concept_sets: Sequence[ConceptSetSpec],
) -> list[tuple[int, int, int, int, int]]:
    rows: list[tuple[int, int, int, int, int]] = []
    for cs in concept_sets:
        # Deduplicate identical flag tuples within a codeset cleanly.
        seen: set[tuple[int, int, int, int]] = set()
        for item in cs.items:
            key = (
                item.concept_id,
                1 if item.is_excluded else 0,
                1 if item.include_descendants else 0,
                1 if item.include_mapped else 0,
            )
            if key not in seen:
                seen.add(key)
                rows.append((cs.codeset_id, *key))
    return rows


def _branch_union_sql(
    vocab_schema: str,
    spec: DialectSpec,
    seed_cte: str,
    *,
    excluded_flag: int,
    has_desc: bool,
    has_mapped: bool,
    has_mapped_desc: bool,
) -> str:
    """Build Circe-identical resolution SQL (preserving invalid_reason asymmetry).

    Direct items verify presence in ``concept`` without filtering ``invalid_reason``
    (matching Java CIRCE-BE / CircePy). Descendant expansions filter ``c.invalid_reason IS NULL``.
    """
    concept_tbl = spec.qualify(vocab_schema, "concept")
    anc_tbl = spec.qualify(vocab_schema, "concept_ancestor")
    rel_tbl = spec.qualify(vocab_schema, "concept_relationship")

    branches = [
        f"  SELECT s.codeset_id, c.concept_id\n"
        f"  FROM {seed_cte} s\n"
        f"  JOIN {concept_tbl} c ON c.concept_id = s.concept_id\n"
        f"  WHERE s.is_excluded = {excluded_flag}"
    ]
    if has_desc:
        branches.append(
            f"  SELECT s.codeset_id, c.concept_id\n"
            f"  FROM {seed_cte} s\n"
            f"  JOIN {anc_tbl} ca ON ca.ancestor_concept_id = s.concept_id\n"
            f"  JOIN {concept_tbl} c ON c.concept_id = ca.descendant_concept_id\n"
            f"  WHERE s.is_excluded = {excluded_flag} AND s.inc_desc = 1 "
            "AND c.invalid_reason IS NULL"
        )
    if has_mapped:
        map_branches = [
            f"    SELECT s.codeset_id, c.concept_id\n"
            f"    FROM {seed_cte} s\n"
            f"    JOIN {concept_tbl} c ON c.concept_id = s.concept_id\n"
            f"    WHERE s.is_excluded = {excluded_flag} AND s.inc_map = 1"
        ]
        if has_mapped_desc:
            map_branches.append(
                f"    SELECT s.codeset_id, c.concept_id\n"
                f"    FROM {seed_cte} s\n"
                f"    JOIN {anc_tbl} ca ON ca.ancestor_concept_id = s.concept_id\n"
                f"    JOIN {concept_tbl} c ON c.concept_id = ca.descendant_concept_id\n"
                f"    WHERE s.is_excluded = {excluded_flag} AND s.inc_desc = 1 "
                "AND s.inc_map = 1 AND c.invalid_reason IS NULL"
            )
        mapped_inner = "\n    UNION\n".join(map_branches)
        branches.append(
            f"  SELECT DISTINCT m.codeset_id, cr.concept_id_1 AS concept_id\n"
            f"  FROM (\n{mapped_inner}\n  ) m\n"
            f"  JOIN {rel_tbl} cr\n"
            f"    ON cr.concept_id_2 = m.concept_id\n"
            f"   AND cr.relationship_id = 'Maps to'\n"
            f"   AND cr.invalid_reason IS NULL"
        )
    return "\n  UNION\n".join(branches)


def build_consolidated_codesets_sql(
    concept_sets: Sequence[ConceptSetSpec],
    spec: DialectSpec,
    *,
    vocab_schema: str,
    codesets_phys: str,
    work_schema: str | None = None,
    unlogged: bool = False,
    seed_scratch_phys: str | None = None,
    inline_threshold: int = 500,
) -> tuple[list[str], str]:
    """Return SQL statements building ``Codesets`` in one consolidated query.

    Returns ``(statements, codesets_ref)``. If a temporary/scratch seed table is
    used (when total items exceed ``inline_threshold``), ``statements`` creates,
    populates, uses, and immediately drops the seed table.
    """
    all_rows = _seed_rows_from_specs(concept_sets)
    codesets_ref = spec.scratch_table_ref(codesets_phys, work_schema=work_schema, unlogged=unlogged)
    drop_target = spec.drop_scratch_table_sql(
        codesets_phys, work_schema=work_schema, unlogged=unlogged
    )

    inc_rows = [r for r in all_rows if r[2] == 0]
    if not inc_rows:
        select_empty = (
            "SELECT CAST(0 AS INT) AS codeset_id, CAST(0 AS BIGINT) AS concept_id\nWHERE 1 = 0"
        )
        create_sql = spec.create_scratch_table_sql(
            codesets_phys, select_empty, work_schema=work_schema, unlogged=unlogged
        )
        if spec.name == "databricks":
            return [create_sql], codesets_ref
        return [drop_target, create_sql], codesets_ref

    exc_rows = [r for r in all_rows if r[2] == 1]
    inc_has_desc = any(r[3] == 1 for r in inc_rows)
    inc_has_map = any(r[4] == 1 for r in inc_rows)
    inc_has_map_desc = any(r[3] == 1 and r[4] == 1 for r in inc_rows)

    exc_has_any = len(exc_rows) > 0
    exc_has_desc = any(r[3] == 1 for r in exc_rows)
    exc_has_map = any(r[4] == 1 for r in exc_rows)
    exc_has_map_desc = any(r[3] == 1 and r[4] == 1 for r in exc_rows)

    stmts: list[str] = []
    seed_ref_to_drop: str | None = None
    active_rows = inc_rows + exc_rows

    if len(active_rows) <= inline_threshold or seed_scratch_phys is None:
        val_tuples = ",\n    ".join(
            f"(CAST({cs} AS INT), CAST({cid} AS BIGINT), {exc}, {desc}, {mp})"
            for cs, cid, exc, desc, mp in active_rows
        )
        if spec.name == "databricks":
            values_from = (
                f"  FROM VALUES\n    {val_tuples}\n  "
                "AS _v(codeset_id, concept_id, is_excluded, inc_desc, inc_map)\n"
            )
        else:
            values_from = (
                f"  FROM (VALUES\n    {val_tuples}\n  ) "
                "AS _v(codeset_id, concept_id, is_excluded, inc_desc, inc_map)\n"
            )
        seed_cte_def = (
            "_cs_seed AS (\n"
            "  SELECT codeset_id, concept_id, is_excluded, inc_desc, inc_map\n"
            f"{values_from}"
            ")"
        )
        seed_name = "_cs_seed"
        ctes = [seed_cte_def]
    else:
        seed_ref = spec.scratch_table_ref(
            seed_scratch_phys, work_schema=work_schema, unlogged=unlogged
        )
        seed_ref_to_drop = seed_scratch_phys
        if spec.name != "databricks":
            stmts.append(
                spec.drop_scratch_table_sql(
                    seed_scratch_phys, work_schema=work_schema, unlogged=unlogged
                )
            )
        stmts.append(
            spec.create_empty_scratch_table_sql(
                seed_scratch_phys,
                (
                    ("codeset_id", "INT"),
                    ("concept_id", "BIGINT"),
                    ("is_excluded", "SMALLINT"),
                    ("inc_desc", "SMALLINT"),
                    ("inc_map", "SMALLINT"),
                ),
                work_schema=work_schema,
                unlogged=unlogged,
            )
        )
        for start in range(0, len(active_rows), inline_threshold):
            chunk = active_rows[start : start + inline_threshold]
            vals = ",\n".join(
                f"({cs}, {cid}, {exc}, {desc}, {mp})" for cs, cid, exc, desc, mp in chunk
            )
            stmts.append(
                f"INSERT INTO {seed_ref} "
                "(codeset_id, concept_id, is_excluded, inc_desc, inc_map) VALUES\n"
                f"{vals}"
            )
        an_seed = spec.analyze_sql(seed_ref)
        if an_seed is not None:
            stmts.append(an_seed)
        seed_name = seed_ref
        ctes = []

    inc_sql = _branch_union_sql(
        vocab_schema,
        spec,
        seed_name,
        excluded_flag=0,
        has_desc=inc_has_desc,
        has_mapped=inc_has_map,
        has_mapped_desc=inc_has_map_desc,
    )
    ctes.append(f"_cs_inc AS (\n{inc_sql}\n)")

    if exc_has_any:
        exc_sql = _branch_union_sql(
            vocab_schema,
            spec,
            seed_name,
            excluded_flag=1,
            has_desc=exc_has_desc,
            has_mapped=exc_has_map,
            has_mapped_desc=exc_has_map_desc,
        )
        ctes.append(f"_cs_exc AS (\n{exc_sql}\n)")
        final_select = (
            "WITH "
            + ",\n".join(ctes)
            + "\nSELECT DISTINCT CAST(i.codeset_id AS INT) AS codeset_id,\n"
            "  CAST(i.concept_id AS BIGINT) AS concept_id\n"
            "FROM _cs_inc i\n"
            "LEFT JOIN _cs_exc e ON e.codeset_id = i.codeset_id AND e.concept_id = i.concept_id\n"
            "WHERE e.concept_id IS NULL"
        )
    else:
        final_select = (
            "WITH "
            + ",\n".join(ctes)
            + "\nSELECT DISTINCT CAST(i.codeset_id AS INT) AS codeset_id,\n"
            "  CAST(i.concept_id AS BIGINT) AS concept_id\n"
            "FROM _cs_inc i"
        )

    if spec.name != "databricks":
        stmts.append(drop_target)
    stmts.append(
        spec.create_scratch_table_sql(
            codesets_phys, final_select, work_schema=work_schema, unlogged=unlogged
        )
    )
    if seed_ref_to_drop is not None:
        stmts.append(
            spec.drop_scratch_table_sql(
                seed_ref_to_drop, work_schema=work_schema, unlogged=unlogged
            )
        )
    return stmts, codesets_ref
