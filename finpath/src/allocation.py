"""Horizon glide path + economy tilt + risk cap; surplus split across goals."""
import pandas as pd

CLASSES = ["equity", "debt", "gold", "cash_fd"]
CLASS_MAP = {"equity": "index_fund", "debt": "debt_fund", "gold": "gold", "cash_fd": "fd"}
SCORE_COLS = ["safety", "liquidity", "inflation_beating", "tax_eff"]


def load_assumptions(path):
    """assumptions.csv: asset, exp_return, volatility (PERCENT), safety, liquidity,
    inflation_beating, tax_eff (scores 1-5). Returns DataFrame indexed by asset (decimals)."""
    df = pd.read_csv(path)
    need = ["asset", "exp_return", "volatility"] + SCORE_COLS
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise KeyError(f"assumptions.csv is missing columns: {miss}")
    df["exp_return"] /= 100
    df["volatility"] /= 100
    return df.set_index("asset")


def class_params(assump):
    """{class: (mean, std)} for the 4 allocation classes."""
    for a in CLASS_MAP.values():
        if a not in assump.index:
            raise KeyError(f"assumptions.csv has no row for '{a}'")
    return {c: (assump.loc[a, "exp_return"], assump.loc[a, "volatility"]) for c, a in CLASS_MAP.items()}


def base_allocation(years):
    """Glide path: less equity as the goal gets closer."""
    if years < 1:
        return {"equity": 0, "debt": 0, "gold": 0, "cash_fd": 1.0}
    if years < 3:
        return {"equity": 0, "debt": .40, "gold": 0, "cash_fd": .60}
    if years < 5:
        return {"equity": .25, "debt": .50, "gold": .10, "cash_fd": .15}
    if years < 10:
        return {"equity": .50, "debt": .30, "gold": .10, "cash_fd": .10}
    return {"equity": .70, "debt": .15, "gold": .10, "cash_fd": .05}


def final_allocation(years, risk_level, tilt, equity_caps=None):
    """Base + economy tilt, then enforce risk cap and the no-equity-under-3-years rule."""
    from .risk_profile import EQUITY_CAP
    caps = equity_caps or EQUITY_CAP
    a = base_allocation(years)
    a = {c: max(0.0, a[c] + tilt.get(c, 0.0)) for c in CLASSES}
    if years < 3:
        a["equity"] = 0.0                       # short goals never get equity
    cap = caps[risk_level]
    if a["equity"] > cap:                       # excess goes to debt
        a["debt"] += a["equity"] - cap
        a["equity"] = cap
    s = sum(a.values())
    return {c: round(v / s, 3) for c, v in a.items()}


def blended_stats(alloc, params):
    """Portfolio mean (weighted) and std (weighted sum = assumes perfect correlation, conservative)."""
    mean = sum(alloc[c] * params[c][0] for c in CLASSES)
    std = sum(alloc[c] * params[c][1] for c in CLASSES)
    return mean, std


def allocate_surplus(needs, weights, free, buffer=1.3):
    """Split monthly surplus by priority weight; no goal gets more than buffer x its need;
    leftovers are redistributed to goals that are not yet fully funded."""
    n = len(needs)
    got, remaining, active = [0.0] * n, float(free), set(range(n))
    for _ in range(n + 1):
        if remaining <= 1e-9 or not active:
            break
        wsum = sum(weights[i] for i in active)
        spill = 0.0
        for i in list(active):
            share = remaining * weights[i] / wsum
            give = min(share, max(needs[i] * buffer - got[i], 0.0))
            got[i] += give
            spill += share - give
            if give < share - 1e-9:
                active.discard(i)
        remaining = spill
    return got
