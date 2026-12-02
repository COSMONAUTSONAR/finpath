"""Risk quiz, risk tolerance vs capacity, and safety-first checklist."""

LEVELS = ["Conservative", "Moderate", "Aggressive"]
EQUITY_CAP = {0: 0.30, 1: 0.60, 2: 0.80}  # max share in equity per risk level

# Each option: (text, score 1-3)
QUIZ = [
    ("If your investment fell 20% in a month, you would...",
     [("Sell everything", 1), ("Wait and watch", 2), ("Buy more", 3)]),
    ("How long can you leave invested money untouched?",
     [("Under 2 years", 1), ("2 to 5 years", 2), ("More than 5 years", 3)]),
    ("What is your main aim?",
     [("Protect my money", 1), ("Balance safety and growth", 2), ("Grow wealth", 3)]),
    ("Your experience with investing?",
     [("None", 1), ("Some", 2), ("Experienced", 3)]),
    ("Which yearly return pattern do you prefer?",
     [("Steady 6% every year", 1), ("Between 2% and 12%", 2), ("Between -10% and +25%", 3)]),
]


def risk_tolerance(answers):
    """answers: list of 5 scores (1-3). Returns level 0/1/2."""
    if len(answers) != len(QUIZ):
        raise ValueError(f"Expected {len(QUIZ)} quiz answers, got {len(answers)}")
    s = sum(answers)
    return 0 if s <= 8 else 1 if s <= 11 else 2


def risk_capacity(income_stable, dependents, ef_months, horizon_years):
    """How much risk the person can AFFORD (not just stomach). Returns level 0/1/2."""
    pts = 1.0 if income_stable else 0.0
    pts += 1.0 if dependents <= 1 else 0.0
    pts += 1.0 if ef_months >= 6 else 0.5 if ef_months >= 3 else 0.0
    pts += 1.0 if horizon_years >= 5 else 0.5 if horizon_years >= 3 else 0.0
    return 0 if pts <= 1.5 else 1 if pts <= 3 else 2


def final_risk(tolerance, capacity):
    """Final level = the LOWER of tolerance and capacity."""
    lvl = min(tolerance, capacity)
    if tolerance == capacity:
        why = f"Your comfort and your situation agree: {LEVELS[lvl]}."
    elif tolerance > capacity:
        why = (f"You are comfortable with {LEVELS[tolerance]} risk, but your situation "
               f"(income stability, dependents, savings, timeline) supports only {LEVELS[capacity]}.")
    else:
        why = (f"Your situation could handle {LEVELS[capacity]} risk, but you prefer "
               f"{LEVELS[tolerance]}, so we respect that.")
    return {"level": lvl, "name": LEVELS[lvl], "equity_cap": EQUITY_CAP[lvl], "reason": why}


def safety_checks(monthly_expenses, liquid_savings, dependents, has_term, has_health,
                  loan_rate=None, expected_return=0.08):
    """Fix-first checklist. Returns list of {check, passed, advice}."""
    ef = liquid_savings / max(monthly_expenses, 1)
    out = [
        {"check": "Emergency fund (3-6 months of expenses)", "passed": ef >= 3,
         "advice": f"You have about {ef:.1f} months. Build this first, in a savings account or liquid fund."},
        {"check": "Health insurance", "passed": bool(has_health),
         "advice": "One hospital bill can wipe out years of savings. Get cover before investing."},
        {"check": "Term life insurance (needed if anyone depends on you)",
         "passed": bool(has_term) or dependents == 0,
         "advice": "With dependents, a pure term plan protects them. It is cheap compared with other plans."},
        {"check": "No loan costlier than expected investment returns",
         "passed": loan_rate is None or loan_rate <= expected_return,
         "advice": "Repaying a loan costing more than your likely returns is a guaranteed 'return'. Clear it first."},
    ]
    return out
