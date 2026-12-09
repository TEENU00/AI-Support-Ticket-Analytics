import pytest

from app.sql_safety import UnsafeSQLError, balance_parentheses, validate_select_only


@pytest.mark.parametrize("sql", [
    "DROP TABLE tickets",
    "DELETE FROM tickets WHERE status = 'Open'",
    "UPDATE tickets SET status = 'Resolved'",
    "SELECT * FROM tickets; DROP TABLE tickets",
    "ATTACH DATABASE '/etc/passwd' AS x",
    "SELECT * FROM sqlite_master",
])
def test_rejects_unsafe_sql(sql):
    with pytest.raises(UnsafeSQLError):
        validate_select_only(sql)


def test_accepts_plain_select():
    sql = "SELECT COUNT(*) FROM tickets WHERE status = 'Open'"
    assert validate_select_only(sql) == sql


def test_balance_parentheses_drops_unmatched_close():
    broken = "SELECT * FROM tickets WHERE (a = 1 OR (b = 2))) LIMIT 10"
    fixed = balance_parentheses(broken)
    assert fixed.count("(") == fixed.count(")")
    assert fixed == "SELECT * FROM tickets WHERE (a = 1 OR (b = 2)) LIMIT 10"


def test_balance_parentheses_closes_unclosed_open():
    broken = "SELECT * FROM tickets WHERE (a = 1 AND (b = 2"
    fixed = balance_parentheses(broken)
    assert fixed.count("(") == fixed.count(")")


def test_balance_parentheses_ignores_parens_in_string_literals():
    sql = "SELECT * FROM tickets WHERE issue_summary = 'cost (approx)'"
    assert balance_parentheses(sql) == sql


def test_balance_parentheses_noop_on_balanced_sql():
    sql = "SELECT * FROM tickets WHERE (status = 'Open' AND (priority = 'High'))"
    assert balance_parentheses(sql) == sql
