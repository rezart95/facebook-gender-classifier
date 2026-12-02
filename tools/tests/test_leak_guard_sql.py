"""Leak guard: SQL scripts are allowed under infra/sql/ only, and never with a P-ID in them."""

import importlib.util
from pathlib import Path

GUARD_PATH = Path(__file__).resolve().parents[1] / "leak_guard.py"
_spec = importlib.util.spec_from_file_location("leak_guard_sql_under_test", GUARD_PATH)
assert _spec is not None and _spec.loader is not None
leak_guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(leak_guard)

ROLE_SQL = b"GRANT SELECT ON ALL TABLES IN SCHEMA public TO fbgc_api_read;\n"


def check(rel: str, data: bytes) -> list[str]:
    return leak_guard.check_file(rel, data, set(), set(), True)


def test_a_role_script_under_infra_sql_is_allowed() -> None:
    assert check("infra/sql/api_readonly_role.sql", ROLE_SQL) == []


def test_sql_elsewhere_and_other_data_under_infra_sql_are_refused() -> None:
    assert "data files are only allowed" in check("infra/dump.sql", ROLE_SQL)[0]
    assert "data files are only allowed" in check("infra/sql/rows.parquet", b"")[0]


def test_a_pid_in_an_sql_script_is_refused() -> None:
    script = ("INSERT INTO participants VALUES ('P" + "012');\n").encode()
    problems = check("infra/sql/seed.sql", script)
    assert any("participant id" in problem for problem in problems)
