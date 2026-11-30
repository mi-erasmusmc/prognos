"""Byte-for-byte parity and fallback tests for prognos._cohorts._fast_sqlrender."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable

import pytest

from prognos._cohorts._fast_sqlrender import (
    _build_fast_translator,
    _parse_blocks,
    _search_and_replace_tokens,
    _search_with_end,
    make_fast_translator,
    tokenize_sql,
)
from prognos._cohorts.circe import import_circe

pytestmark = pytest.mark.cohorts


def _require_circe() -> None:
    pytest.importorskip("circe")


def _direct_fast_translate() -> Callable[..., str]:
    from circe.sqlrender import split_sql
    from circe.sqlrender.patterns import get_global_session_id, load_patterns
    from circe.sqlrender.translator import SqlTranslateError

    return _build_fast_translator(
        load_patterns,
        get_global_session_id,
        SqlTranslateError,
        split_sql,
    )


def test_importing_fast_sqlrender_does_not_import_circe() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, prognos._cohorts._fast_sqlrender; "
                "assert not any(m == 'circe' or m.startswith('circe.') for m in sys.modules)"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_tokenize_sql_parity_all_ascii_comments_quotes_and_unicode() -> None:
    _require_circe()
    from circe.sqlrender.tokenizer import tokenize_sql as orig_tokenize

    cases = [
        "",
        "SELECT 1;",
        "".join(chr(i) for i in range(128)),
        "SELECT 1 -- comment\n + 2 --hint keep\n + 3 --hintfoo keep\n + 4 --hi",
        "SELECT /* a */ 1 /**/ + /*/ 2 + /* unclosed",
        "/*/ SELECT 1; /* comment */",
        "/*/ SELECT 1 */",
        "SELECT /*/ 1 /*/ 2;",
        """SELECT '-- not comment', '/* also not */', "col--name", "a'b" FROM t;""",
        "SELECT @@var, @param, #temp_1 FROM cdm.person;",
        "SELECT café_1, 'naïve -- not comment' FROM über_table -- café comment\n;",
    ]
    for sql in cases:
        orig = [(t.start, t.end, t.text, t.in_quotes) for t in orig_tokenize(sql)]
        fast = [(t.start, t.end, t.text, t.in_quotes) for t in tokenize_sql(sql)]
        assert fast == orig, f"Token mismatch on {sql!r}"


@pytest.mark.parametrize(
    "dialect",
    ["duckdb", "postgresql", "sql server", "spark"],
    ids=["dialect_duckdb", "dialect_pg", "dialect_sqlserver", "dialect_spark"],
)
def test_fast_translate_matches_circepy_byte_for_byte_across_dialects(dialect: str) -> None:
    _require_circe()
    from circe.sqlrender import translate as orig_translate

    fast_translate = _direct_fast_translate()
    sql = """
CREATE TABLE #Codesets (
  codeset_id int NOT NULL,
  concept_id bigint NOT NULL
);

INSERT INTO #Codesets (codeset_id, concept_id)
SELECT 0 as codeset_id, c.concept_id FROM (
  select concept_id from cdm.CONCEPT where concept_id in (100, 200)
) C;

UPDATE STATISTICS #Codesets;

SELECT person_id,
       DATEADD(day, 30, DATEADD(day, -7, start_date)) AS shifted,
       DATEFROMPARTS(YEAR(start_date), 1, 1) AS jan1,
       'it''s a test' AS label
INTO #qualified_events
FROM cdm.condition_occurrence
WHERE condition_concept_id IN (SELECT concept_id FROM #Codesets WHERE codeset_id = 0);

SELECT 1; SELECT 2;

TRUNCATE TABLE #qualified_events;
DROP TABLE #qualified_events;
TRUNCATE TABLE #Codesets;
DROP TABLE #Codesets;
"""
    temp_schema = "work" if dialect == "spark" else None
    expected = orig_translate(
        sql, dialect, session_id="abcd1234", temp_emulation_schema=temp_schema
    )
    got = fast_translate(sql, dialect, session_id="abcd1234", temp_emulation_schema=temp_schema)
    assert got == expected


def test_fast_translate_parity_on_adversarial_edge_cases() -> None:
    _require_circe()
    from circe.sqlrender import translate as orig_translate
    from circe.sqlrender.translator import SqlTranslateError

    fast = _direct_fast_translate()
    cases: list[tuple[str, str, str | None]] = [
        # Unbalanced `--comment` in 2nd match must not drop subsequent matches
        ("SELECT #t1.c1, #t2.c2--comment\n, #t3.c3 FROM t;", "spark", "work"),
        # `/*/` inside 2nd match must not drop subsequent matches
        ("SELECT COUNT_BIG(x), COUNT_BIG(y /*/ ), COUNT_BIG(z);", "duckdb", None),
        # SQLite nested UNION must not retroactively strip outer paren
        ("SELECT * FROM ((SELECT (1)) UNION SELECT 2) UNION SELECT 3;", "sqlite", None),
        # Adjacent-character comment fusion on empty deletion (`#` -> ``)
        ("SELECT -#- #b;", "duckdb", None),
        ("SELECT /#* #b */ 1;", "duckdb", None),
        # Bare \r must not split statements
        ("CREATE INDEX i ON t (c);\rSELECT YEAR(d);", "redshift", None),
        # Pre-existing blank line stripped before later rules
        ("ALTER TABLE t ALTER COLUMN col\n \nINT;", "postgresql", None),
        # Regex spanning semicolon in PostgreSQL ALTER COLUMN rule
        ("ALTER TABLE t ALTER COLUMN c;\n x INT;", "postgresql", None),
        # Quote-stripping unmasking /* across statement boundary
        ('SELECT "a/*b";\nSELECT COUNT_BIG(x);', "spark", "work"),
        # Oracle paren-creating rule across statement boundary
        ("SELECT <par_open> 1;\nSELECT 2 <par_close>;", "oracle", None),
        # BigQuery NBSP before leading-regex `+` must not loop
        ("SELECT a\xa0+ 'b';", "bigquery", None),
    ]
    for sql, dialect, temp_schema in cases:
        expected = orig_translate(
            sql, dialect, session_id="abcd1234", temp_emulation_schema=temp_schema
        )
        got = fast(sql, dialect, session_id="abcd1234", temp_emulation_schema=temp_schema)
        assert got == expected, f"Mismatch for {dialect!r} on {sql!r}"

    # Empty pattern, `^` start anchor, and trailing-regex partial-token replacement
    assert _search_with_end("", [], ())[0].start == -1
    assert _search_with_end("SELECT 1;", tokenize_sql("select 1;"), ())[0].start == -1
    pat_anchor = _parse_blocks("foo @@(^bar)x", SqlTranslateError)
    sql_a = "SELECT foo bar;"
    assert _search_with_end(sql_a, tokenize_sql(sql_a.lower()), pat_anchor)[0].start == 7
    pat_trail = _parse_blocks("bar @@([0-9]+)n", SqlTranslateError)
    sql_t = "bar 123bar 456"
    out_t, _, _ = _search_and_replace_tokens(
        sql_t, tokenize_sql(sql_t.lower()), pat_trail, "baz(@@n)", can_batch=False
    )
    assert out_t == "baz(123)baz(456)"


@pytest.mark.parametrize(
    "dialect",
    ["duckdb", "postgresql", "sql server", "spark"],
    ids=["dialect_duckdb", "dialect_pg", "dialect_sqlserver", "dialect_spark"],
)
def test_fast_translate_parity_on_generated_circe_cohort(dialect: str) -> None:
    _require_circe()
    from circe.sqlrender import translate as orig_translate

    api = import_circe()
    definition = json.dumps(
        {
            "ConceptSets": [
                {
                    "id": 0,
                    "name": "Target drug",
                    "expression": {
                        "items": [
                            {
                                "concept": {"CONCEPT_ID": 1118084},
                                "includeDescendants": True,
                            }
                        ]
                    },
                },
                {
                    "id": 1,
                    "name": "Prior condition",
                    "expression": {
                        "items": [
                            {
                                "concept": {"CONCEPT_ID": 192671},
                                "includeDescendants": True,
                            }
                        ]
                    },
                },
            ],
            "PrimaryCriteria": {
                "CriteriaList": [{"DrugExposure": {"CodesetId": 0}}],
                "ObservationWindow": {"PriorDays": 365, "PostDays": 0},
                "PrimaryCriteriaLimit": {"Type": "First"},
            },
            "InclusionRules": [
                {
                    "name": "Has prior condition",
                    "expression": {
                        "Type": "ALL",
                        "CriteriaList": [
                            {
                                "Criteria": {"ConditionOccurrence": {"CodesetId": 1}},
                                "StartWindow": {
                                    "Start": {"Days": 365, "Coeff": -1},
                                    "End": {"Days": 0, "Coeff": -1},
                                },
                                "Occurrence": {"Type": 2, "Count": 1},
                            }
                        ],
                    },
                }
            ],
            "QualifiedLimit": {"Type": "First"},
            "ExpressionLimit": {"Type": "First"},
            "EndStrategy": {"DateOffset": {"DateField": "StartDate", "Offset": 30}},
            "CollapseSettings": {"CollapseType": "ERA", "EraPad": 0},
        }
    )
    expr = api.cohort_expression_from_json(definition)
    opts = api.build_expression_query_options()
    opts.generate_stats = False
    rendered = api.render(
        api.build_cohort_query(expr, opts),
        cdm_database_schema="main",
        vocabulary_database_schema="main",
        target_database_schema="work",
        results_database_schema="work",
        target_cohort_table="prognos_cohort",
        target_cohort_id=42,
    )
    temp_schema = "work" if dialect == "spark" else None
    expected = orig_translate(
        rendered, dialect, session_id="abcd1234", temp_emulation_schema=temp_schema
    )
    got = api.translate(rendered, dialect, session_id="abcd1234", temp_emulation_schema=temp_schema)
    assert got == expected


def test_make_fast_translator_delegation_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_circe()
    import circe.sqlrender.patterns as _patterns
    import circe.sqlrender.translator as _translator

    # 1. Monkeypatched fallback (not the real circe.sqlrender.translate) is returned untouched.
    def custom_fallback(sql: str, target_dialect: str, **_kwargs: object) -> str:
        return f"custom:{target_dialect}:{sql}"

    assert make_fast_translator(custom_fallback) is custom_fallback

    # 2. When upstream search() already accepts `tokens=`, delegates straight to upstream translate.
    def upstream_fast_search(
        sql: str, parsed_pattern: object, start_token: int = 0, *, tokens: object = None
    ) -> object:
        return (sql, parsed_pattern, start_token, tokens)

    monkeypatch.setattr(_translator, "search", upstream_fast_search)
    assert make_fast_translator(_translator.translate) is _translator.translate
    monkeypatch.undo()

    # 3. Missing internal attribute falls back cleanly without raising AttributeError.
    monkeypatch.delattr(_patterns, "load_patterns")
    assert make_fast_translator(_translator.translate) is _translator.translate


def test_fast_translate_validation_errors_match_circepy() -> None:
    _require_circe()
    from circe.sqlrender.translator import SqlTranslateError

    fast = _direct_fast_translate()
    with pytest.raises(SqlTranslateError):
        fast("SELECT 1;", "duckdb", session_id="short")
    with pytest.raises(SqlTranslateError):
        fast("SELECT 1;", "duckdb", session_id="1bcdefgh")
    with pytest.raises(SqlTranslateError):
        fast("SELECT 1;", "duckdb", session_id="abc_efgh")
    with pytest.raises(SqlTranslateError):
        fast("SELECT 1;", "no_such_dialect")
