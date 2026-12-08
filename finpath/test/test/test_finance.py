"""Tests for the money maths, allocation and scoring weights."""
import pytest
from src.finance import inflate, real_rate, fv_sip, required_sip, free_surplus
from src.allocation import final_allocation, allocate_surplus
from src.instrument_wsm import HORIZON_WEIGHTS, get_weights
from src.economy_engine import analyze


def test_inflate():
    assert inflate(100000, 0.06, 10) == pytest.approx(179084.77, rel=1e-4)


def test_real_rate():
    assert real_rate(0.07, 0.06) == pytest.approx(0.0094, abs=1e-4)


def test_fv_sip_matches_formula():
    r = 1.12 ** (1 / 12) - 1
    expected = 10000 * ((1.12 ** 10 - 1) / r)
    assert fv_sip(10000, 0.12, 10) == pytest.approx(expected, rel=1e-9)


def test_required_sip_roundtrip():
    sip = required_sip(5_000_000, 0.10, 15)
    assert fv_sip(sip, 0.10, 15) == pytest.approx(5_000_000, rel=1e-6)


def test_required_sip_zero_when_already_enough():
    assert required_sip(100000, 0.08, 5, existing=1_000_000) == 0.0


def test_free_surplus_never_negative():
    assert free_surplus(30000, 40000, 5000) == 0.0


@pytest.mark.parametrize("years", [0.5, 2, 4, 8, 15])
@pytest.mark.parametrize("risk", [0, 1, 2])
def test_allocation_sums_to_one_and_respects_limits(years, risk):
    tilt = {"equity": 0.10, "debt": -0.10, "gold": 0.10, "cash_fd": -0.10}   # extreme tilt
    a = final_allocation(years, risk, tilt)
    assert sum(a.values()) == pytest.approx(1.0, abs=0.01)
    assert min(a.values()) >= 0
    assert a["equity"] <= {0: 0.30, 1: 0.60, 2: 0.80}[risk] + 0.01
    if years < 3:
        assert a["equity"] == 0


def test_surplus_split_never_exceeds_free_money():
    got = allocate_surplus([10000, 20000, 5000], [2, 1, 1], 25000)
    assert sum(got) <= 25000 + 1e-6


def test_wsm_weights_sum_to_one():
    for w in HORIZON_WEIGHTS.values():
        assert sum(w) == pytest.approx(1.0)
    for years in (1, 5, 10):
        for risk in (0, 1, 2):
            assert sum(get_weights(years, risk)) == pytest.approx(1.0)


def test_economy_tilt_is_limited():
    snap = dict(repo_rate=.065, cpi_inflation=.09, gdp_growth=.03, fd_rate_1y=.06, fd_rate_5y=.075, as_of_date="t")
    t = analyze(snap)["tilt"]
    assert all(abs(v) <= 0.10 + 1e-9 for v in t.values())
