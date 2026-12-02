"""Monte Carlo goal simulation, verdict and fixes."""
import numpy as np
from .finance import required_sip

REALISTIC_P, STRETCH_P = 0.75, 0.50   # editable thresholds on probability of success


def simulate_goal(target_today, years, inflation, mean, std, monthly_sip, existing=0.0,
                  step_up=0.0, infl_std=0.01, n=5000, seed=42):
    """Simulate n futures. Returns probability of reaching the inflation-adjusted target
    using the SIP the person can actually afford (not the 'required' one)."""
    rng = np.random.default_rng(seed)
    yrs = max(1, int(round(years)))
    infl = np.clip(rng.normal(inflation, infl_std, n), 0, None)
    R = np.clip(rng.normal(mean, std, (n, yrs)), -0.9, None)   # yearly portfolio returns
    bal = np.full(n, float(existing))
    for y in range(yrs):
        r = (1 + R[:, y]) ** (1 / 12) - 1
        safe = np.where(np.abs(r) < 1e-12, 1.0, r)
        f = np.where(np.abs(r) < 1e-12, 12.0, R[:, y] / safe)  # FV factor of 12 monthly payments
        bal = bal * (1 + R[:, y]) + monthly_sip * (1 + step_up) ** y * f
    target = target_today * (1 + infl) ** yrs
    return {"prob": float((bal >= target).mean()), "median": float(np.median(bal)),
            "p10": float(np.percentile(bal, 10)), "p90": float(np.percentile(bal, 90)),
            "target_median": float(np.median(target)), "final_values": bal}


def verdict(prob, realistic=REALISTIC_P, stretch=STRETCH_P):
    return "Realistic" if prob >= realistic else "Stretch" if prob >= stretch else "Unrealistic"


def suggest_fixes(target_today, years, inflation, mean, std, monthly_sip, existing=0.0,
                  goal_prob=REALISTIC_P, n=1500):
    """Smallest changes that make the goal Realistic: extra monthly money, extra years, or lower target."""
    def p(**o):
        k = dict(target_today=target_today, years=years, inflation=inflation, mean=mean, std=std,
                 monthly_sip=monthly_sip, existing=existing, n=n)
        k.update(o)
        return simulate_goal(**k)["prob"]

    fut = target_today * (1 + inflation) ** max(1, int(round(years)))
    start = monthly_sip if monthly_sip > 0 else max(required_sip(fut, mean, years, existing), 1.0)
    extra = next((round(start * m - monthly_sip) for m in np.arange(1.0, 5.01, 0.1)
                  if p(monthly_sip=start * m) >= goal_prob), None)
    add_years = next((a for a in range(1, 16) if p(years=years + a) >= goal_prob), None)
    cut = next((round(target_today * f) for f in np.arange(1.0, 0.09, -0.05)
                if p(target_today=target_today * f) >= goal_prob), None)
    return {"extra_monthly": extra, "extra_years": add_years, "reduced_target": cut}
