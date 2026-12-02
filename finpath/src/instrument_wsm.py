"""Weighted Sum Model: rank instrument categories for a goal (illustrative, not product advice)."""
import pandas as pd

FEATURES = ["return_norm", "safety_norm", "liquidity_norm", "inflation_beating_norm", "tax_eff_norm"]

# weights per horizon bucket; each sums to 1.0
HORIZON_WEIGHTS = {
    "short":  [0.10, 0.40, 0.30, 0.10, 0.10],   # under 3 years
    "medium": [0.25, 0.25, 0.15, 0.20, 0.15],   # 3-7 years
    "long":   [0.30, 0.15, 0.05, 0.30, 0.20],   # over 7 years
}


def get_weights(years, risk_level):
    """Horizon weights, shifted 0.10 toward safety (conservative) or return (aggressive)."""
    w = list(HORIZON_WEIGHTS["short" if years < 3 else "medium" if years <= 7 else "long"])
    if risk_level == 0:
        w[0], w[1] = w[0] - 0.10, w[1] + 0.10
    elif risk_level == 2:
        w[0], w[1] = w[0] + 0.10, w[1] - 0.10
    w = [max(0.0, x) for x in w]
    s = sum(w)
    return [x / s for x in w]


def _minmax(s):
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng else pd.Series(0.5, index=s.index)


def rank_instruments(assump, years, risk_level, top=None):
    """assump: DataFrame from allocation.load_assumptions. Returns ranked DataFrame with Score (0-100)."""
    need = ["exp_return", "safety", "liquidity", "inflation_beating", "tax_eff"]
    miss = [c for c in need if c not in assump.columns]
    if miss:
        raise KeyError(f"Cannot score instruments, missing columns: {miss}")
    d = pd.DataFrame(index=assump.index)
    d["return_norm"] = _minmax(assump["exp_return"])
    d["safety_norm"] = _minmax(assump["safety"])
    d["liquidity_norm"] = _minmax(assump["liquidity"])
    d["inflation_beating_norm"] = _minmax(assump["inflation_beating"])
    d["tax_eff_norm"] = _minmax(assump["tax_eff"])
    w = get_weights(years, risk_level)
    d["Score"] = sum(d[f] * wi for f, wi in zip(FEATURES, w)) * 100
    d = d.sort_values("Score", ascending=False).round(2)
    return d.head(top) if top else d
