"""Reads the market snapshot and turns it into explainable allocation tilts."""
import pandas as pd
from .finance import real_rate

REQUIRED = ["repo_rate", "cpi_inflation", "gdp_growth", "fd_rate_1y", "fd_rate_5y", "as_of_date"]
MAX_TILT = 0.10        # no asset moves more than 10 percentage points
HIGH_INFLATION = 0.06
HIGH_RATE = 0.07       # 5-year FD rate considered "high"
STRONG_GDP, WEAK_GDP = 0.06, 0.04


def load_snapshot(path):
    """CSV (one row, rates in PERCENT) -> dict with decimal rates and as_of_date."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise KeyError(f"market_snapshot.csv is missing columns: {missing}")
    row = df.iloc[0]
    snap = {c: float(row[c]) / 100 for c in REQUIRED if c != "as_of_date"}
    snap["as_of_date"] = str(row["as_of_date"])
    return snap


def analyze(s):
    """Rule table -> {real_fd_rate, tilt, reasons, regime}. All rules are heuristics."""
    infl, gdp = s["cpi_inflation"], s["gdp_growth"]
    real_fd = real_rate(s["fd_rate_1y"], infl)
    tilt = {"equity": 0.0, "debt": 0.0, "gold": 0.0, "cash_fd": 0.0}
    reasons, regime = [], "Balanced"

    def rule(shifts, why, label=None):
        nonlocal regime
        for k, v in shifts.items():
            tilt[k] += v
        reasons.append(why)
        if label and regime == "Balanced":
            regime = label

    if real_fd <= 0.005:
        rule({"equity": .05, "gold": .03, "cash_fd": -.08},
             f"After inflation, a 1-year FD earns only {real_fd*100:.1f}% in real terms, so FDs barely "
             "protect buying power. We shift some money toward inflation-beating assets.", "Inflation squeeze")
    if s["fd_rate_5y"] >= HIGH_RATE:
        rule({"debt": .03, "cash_fd": -.03},
             "Interest rates are high. Locking money for longer (long FDs or longer-term debt funds) "
             "holds today's good rate if rates fall later.", "High-rate")
    if infl >= HIGH_INFLATION:
        rule({"gold": .03, "equity": .02, "cash_fd": -.05},
             "Inflation is high. Gold and shares have historically kept up with rising prices better than cash.",
             "High inflation")
    if gdp >= STRONG_GDP and infl <= 0.05:
        rule({"equity": .04, "debt": -.04},
             "The economy is growing strongly with moderate inflation, which tends to support company profits.",
             "Growth")
    if gdp < WEAK_GDP:
        rule({"equity": -.04, "debt": .04},
             "Economic growth is slow, so we lean a little more toward stable debt.", "Slowdown")
    if not reasons:
        reasons.append("No strong signal from the economy right now, so we keep the standard allocation.")
    tilt = {k: max(-MAX_TILT, min(MAX_TILT, v)) for k, v in tilt.items()}
    return {"real_fd_rate": real_fd, "tilt": tilt, "reasons": reasons, "regime": regime}
