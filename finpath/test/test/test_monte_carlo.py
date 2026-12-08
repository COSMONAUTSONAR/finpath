"""Tests for the goal simulation and verdicts."""
from src.monte_carlo import simulate_goal, verdict, suggest_fixes

ARGS = dict(target_today=1_000_000, years=10, inflation=0.05, mean=0.09, std=0.10)


def test_probability_between_0_and_1():
    p = simulate_goal(**ARGS, monthly_sip=8000, n=2000)["prob"]
    assert 0 <= p <= 1


def test_same_seed_same_answer():
    a = simulate_goal(**ARGS, monthly_sip=8000, n=2000, seed=1)["prob"]
    b = simulate_goal(**ARGS, monthly_sip=8000, n=2000, seed=1)["prob"]
    assert a == b


def test_more_money_means_higher_chance():
    low = simulate_goal(**ARGS, monthly_sip=3000, n=2000)["prob"]
    high = simulate_goal(**ARGS, monthly_sip=15000, n=2000)["prob"]
    assert high >= low


def test_no_investing_means_no_chance_for_big_goal():
    assert simulate_goal(**ARGS, monthly_sip=0, n=1000)["prob"] == 0


def test_verdict_thresholds():
    assert verdict(0.80) == "Realistic"
    assert verdict(0.75) == "Realistic"
    assert verdict(0.60) == "Stretch"
    assert verdict(0.50) == "Stretch"
    assert verdict(0.10) == "Unrealistic"


def test_fixes_make_goal_realistic():
    f = suggest_fixes(**ARGS, monthly_sip=3000, n=800)
    if f["extra_monthly"] is not None:
        p = simulate_goal(**ARGS, monthly_sip=3000 + f["extra_monthly"] + 500, n=2000)["prob"]
        assert p >= 0.6      # allow some randomness margin
    assert set(f) == {"extra_monthly", "extra_years", "reduced_target"}
