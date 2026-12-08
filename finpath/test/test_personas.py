"""End-to-end tests on the 5 test people."""
import pathlib
import pandas as pd
import pytest
from src.economy_engine import load_snapshot
from src.allocation import load_assumptions
from src.ui import run_pipeline

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
SNAP = load_snapshot(DATA / "market_snapshot.csv")
ASSUMP = load_assumptions(DATA / "assumptions.csv")
PERSONAS = pd.read_csv(DATA / "persona_test_cases.csv")


def run(row):
    goals = [dict(name=row[f"g{i}_name"], cost=row[f"g{i}_cost"], years=row[f"g{i}_years"],
                  priority=row[f"g{i}_priority"]) for i in (1, 2)]
    prof = dict(income=row.income, expenses=row.expenses, emis=row.emis, liquid_savings=row.liquid_savings,
                investable=row.investable, dependents=int(row.dependents), stable=bool(row.stable),
                has_term=bool(row.has_term), has_health=bool(row.has_health),
                loan_rate=None if pd.isna(row.loan_rate_pct) else row.loan_rate_pct / 100,
                quiz=[int(row[f"q{i}"]) for i in range(1, 6)])
    return run_pipeline(prof, goals, SNAP, ASSUMP, None, n_sims=1000)


RESULTS = {r.persona: run(r) for r in PERSONAS.itertuples(index=False) for r in [pd.Series(r._asdict())]}


def test_five_personas_loaded():
    assert len(PERSONAS) == 5


@pytest.mark.parametrize("name", list(RESULTS))
def test_outputs_are_valid(name):
    res = RESULTS[name]
    for g in res["facts"]["goals"]:
        assert 0 <= g["prob"] <= 1
        assert g["verdict"] in ("Realistic", "Stretch", "Unrealistic")
        assert sum(g["alloc"].values()) == pytest.approx(1.0, abs=0.01)
        assert g["sip_available"] >= 0
    assert sum(g["sip_available"] for g in res["facts"]["goals"]) <= res["free"] + 5


def test_short_goals_never_hold_shares():
    for res in RESULTS.values():
        for g in res["facts"]["goals"]:
            if g["years"] < 3:
                assert g["alloc"]["equity"] == 0


def test_gig_worker_is_told_to_fix_basics_first():
    res = RESULTS["Gig worker"]
    assert sum(not c["passed"] for c in res["checks"]) >= 2
    assert res["risk"]["name"] == "Conservative"


def test_pre_retiree_big_goal_is_not_realistic():
    goals = {g["name"]: g for g in RESULTS["Pre-retiree"]["facts"]["goals"]}
    assert goals["Retirement top-up"]["verdict"] != "Realistic"
    assert RESULTS["Pre-retiree"]["risk"]["name"] == "Conservative"


def test_unrealistic_goals_get_fix_suggestions():
    for res in RESULTS.values():
        for g in res["facts"]["goals"]:
            if g["verdict"] != "Realistic":
                assert set(g["fixes"]) == {"extra_monthly", "extra_years", "reduced_target"}
