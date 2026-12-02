"""Core finance math. All rates are decimals (0.07 = 7%)."""


def _n(years):
    """Whole number of years (minimum 1)."""
    return max(1, int(round(years)))


def monthly_rate(annual):
    """Effective monthly rate equivalent to an annual rate."""
    return (1 + annual) ** (1 / 12) - 1


def inflate(amount, inflation, years):
    """Cost of something after `years` of inflation."""
    return amount * (1 + inflation) ** _n(years)


def real_rate(nominal, inflation):
    """Fisher real return: what your money really grows after inflation."""
    return (1 + nominal) / (1 + inflation) - 1


def fv_lumpsum(pv, annual_return, years):
    return pv * (1 + annual_return) ** _n(years)


def fv_sip(monthly, annual_return, years, step_up=0.0):
    """Future value of a monthly SIP (end-of-month), with optional yearly step-up."""
    r, bal = monthly_rate(annual_return), 0.0
    f = 12.0 if abs(r) < 1e-12 else ((1 + r) ** 12 - 1) / r
    for y in range(_n(years)):
        bal = bal * (1 + annual_return) + monthly * (1 + step_up) ** y * f
    return bal


def required_sip(target_fv, annual_return, years, existing=0.0, step_up=0.0):
    """Monthly SIP needed to reach target_fv (existing lump sum counted)."""
    need = target_fv - fv_lumpsum(existing, annual_return, years)
    if need <= 0:
        return 0.0
    return need / fv_sip(1.0, annual_return, years, step_up)


def free_surplus(income, expenses, emis, ef_topup=0.0):
    """Monthly money available for goals after expenses, EMIs and emergency top-up."""
    return max(0.0, income - expenses - emis - ef_topup)
