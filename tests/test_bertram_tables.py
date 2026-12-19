"""Every value printed in Bertram's Tables 1 and 2 (72 values), to the five significant digits he prints."""
import pytest

from project.replication import bertram_table1, bertram_table2

CASES = [
    pytest.param(row[f"{col}_paper"], row[f"{col}_ours"], id=f"{name}-{key}={row[key]:g}-{col}")
    for name, table, key, cols in (
        ("table1", bertram_table1(), "c", ("a", "a_approx", "mu", "mu_approx")),
        ("table2", bertram_table2(), "rf", ("a", "S", "mu", "var")),
    )
    for row in table.to_dict("records")
    for col in cols
]


@pytest.mark.parametrize("paper,ours", CASES)
def test_printed_value(paper, ours):
    """Ours, rounded to five significant digits, equals the printed value."""
    assert f"{ours:.4e}" == f"{paper:.4e}"
