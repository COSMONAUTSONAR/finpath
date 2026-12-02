"""End-to-end pipeline, HTML report, plots and the ipywidgets UI."""
import html
from .finance import inflate, required_sip, free_surplus
from .risk_profile import QUIZ, risk_tolerance, risk_capacity, final_risk, safety_checks
from .economy_engine import analyze
from .allocation import final_allocation, blended_stats, allocate_surplus, class_params
from .instrument_wsm import rank_instruments
from .monte_carlo import simulate_goal, verdict, suggest_fixes
from .llm_explainer import explain
from .retrieval_qa import retrieve, answer

DISCLAIMER = ("Educational tool only. This is not SEBI-registered investment advice. Returns are assumptions, "
              "not guarantees. Speak to a qualified adviser before investing.")
COLORS = {"Realistic": "#2e7d32", "Stretch": "#ef6c00", "Unrealistic": "#c62828"}


def run_pipeline(profile, goals, snapshot, assumptions, regime_bundle=None, n_sims=5000):
    """profile keys: income, expenses, emis, liquid_savings, investable, dependents, stable, has_term,
    has_health, loan_rate, quiz. goals: list of {name, cost, years, priority 'must'|'nice'}."""
    p = profile
    horizon = max(g["years"] for g in goals)
    ef_months = p["liquid_savings"] / max(p["expenses"], 1)
    risk = final_risk(risk_tolerance(p["quiz"]),
                      risk_capacity(p["stable"], p["dependents"], ef_months, horizon))
    eco = analyze(snapshot)
    checks = safety_checks(p["expenses"], p["liquid_savings"], p["dependents"], p["has_term"],
                           p["has_health"], p.get("loan_rate"), assumptions.loc["index_fund", "exp_return"])
    surplus = max(0.0, p["income"] - p["expenses"] - p["emis"])
    topup = 0.2 * surplus if ef_months < 6 else 0.0
    free = free_surplus(p["income"], p["expenses"], p["emis"], topup)
    params, infl = class_params(assumptions), snapshot["cpi_inflation"]

    rows = []
    for g in goals:
        yrs = max(1, int(round(g["years"])))
        alloc = final_allocation(yrs, risk["level"], eco["tilt"])
        mean, std = blended_stats(alloc, params)
        fut = inflate(g["cost"], infl, yrs)
        exist = p.get("investable", 0.0) / len(goals)
        rows.append({"goal": g, "yrs": yrs, "alloc": alloc, "mean": mean, "std": std, "future_cost": fut,
                     "existing": exist, "need": required_sip(fut, mean, yrs, existing=exist)})
    weights = [2.0 if r["goal"].get("priority", "must") == "must" else 1.0 for r in rows]
    shares = allocate_surplus([r["need"] for r in rows], weights, free)

    for r, sip in zip(rows, shares):
        g = r["goal"]
        sim = simulate_goal(g["cost"], r["yrs"], infl, r["mean"], r["std"], sip, r["existing"], n=n_sims)
        r.update(sip=sip, sim=sim, verdict=verdict(sim["prob"]),
                 ranking=rank_instruments(assumptions, r["yrs"], risk["level"], top=3))
        r["fixes"] = (suggest_fixes(g["cost"], r["yrs"], infl, r["mean"], r["std"], sip, r["existing"])
                      if r["verdict"] != "Realistic" else {})

    regime = eco["regime"]
    if regime_bundle is not None:
        from .regime_kmeans import current_regime
        regime = f"{eco['regime']} (today resembles: {current_regime(regime_bundle, infl, snapshot['gdp_growth'], eco['real_fd_rate'])})"
    facts = {"as_of": snapshot["as_of_date"], "inflation": round(infl, 4),
             "real_fd_rate": round(eco["real_fd_rate"], 4), "regime": regime,
             "goals": [{"name": r["goal"]["name"], "years": r["yrs"], "target_today": round(r["goal"]["cost"]),
                        "future_cost": round(r["future_cost"]), "sip_needed": round(r["need"]),
                        "sip_available": round(r["sip"]), "prob": round(r["sim"]["prob"], 2),
                        "verdict": r["verdict"], "alloc": r["alloc"], "fixes": r["fixes"]} for r in rows]}
    return {"risk": risk, "checks": checks, "eco": eco, "free": free, "topup": topup, "ef_months": ef_months,
            "goals": rows, "facts": facts, "as_of": snapshot["as_of_date"]}


def render_html(res, explanation, gloss_index=None):
    e = html.escape
    h = [f"<div style='font-family:sans-serif;max-width:900px'><h2>Your FinPath plan</h2>",
         f"<p><b>Risk level:</b> {res['risk']['name']} &mdash; {e(res['risk']['reason'])}</p>",
         f"<p><b>Monthly money free for goals:</b> Rs {res['free']:,.0f}"
         f"{' (after setting aside Rs %s for your emergency fund)' % format(res['topup'], ',.0f') if res['topup'] else ''}</p>",
         "<h3>Fix first</h3><ul>"]
    for c in res["checks"]:
        h.append(f"<li>{'&#9989;' if c['passed'] else '&#10060;'} {e(c['check'])}"
                 f"{'' if c['passed'] else ' &mdash; ' + e(c['advice'])}</li>")
    h.append("</ul><h3>The economy right now</h3><ul>")
    h += [f"<li>{e(r)}</li>" for r in res["eco"]["reasons"]] + ["</ul>"]
    for r in res["goals"]:
        g, col = r["goal"], COLORS[r["verdict"]]
        a = ", ".join(f"{k.replace('_fd', '/FD')} {v*100:.0f}%" for k, v in r["alloc"].items() if v > 0)
        top = ", ".join(f"{i} ({s:.0f})" for i, s in r["ranking"]["Score"].items())
        h.append(f"<div style='border-left:6px solid {col};padding:6px 12px;margin:10px 0;background:#fafafa'>"
                 f"<h3>{e(g['name'])} &mdash; <span style='color:{col}'>{r['verdict']}</span> "
                 f"({r['sim']['prob']*100:.0f}% chance)</h3>"
                 f"<p>Cost today Rs {g['cost']:,.0f} &rarr; about Rs {r['future_cost']:,.0f} in {r['yrs']} years. "
                 f"Needed: Rs {r['need']:,.0f}/month. You can give: Rs {r['sip']:,.0f}/month.</p>"
                 f"<p><b>Suggested mix:</b> {a}<br><b>Best-fit categories:</b> {e(top)}</p>")
        f = r["fixes"]
        if f:
            h.append("<p><b>To make it realistic:</b> " + "; ".join(x for x in [
                f"invest Rs {f['extra_monthly']:,.0f} more per month" if f.get("extra_monthly") is not None else "",
                f"wait {f['extra_years']} more years" if f.get("extra_years") is not None else "",
                f"aim for about Rs {f['reduced_target']:,.0f} (today's money)" if f.get("reduced_target") is not None else ""] if x) + "</p>")
        h.append("</div>")
    h.append(f"<h3>In simple words</h3><p>{e(explanation).replace(chr(10), '<br>')}</p>")
    if gloss_index:
        gl = gloss_index["glossary"]
        keys = [k for k in ("inflation", "real_return", "asset_allocation") if k in gl]
        if not all(c["passed"] for c in res["checks"]) and "emergency_fund" in gl:
            keys.append("emergency_fund")
        h.append("<h3>Words used above</h3>" + "".join(
            f"<p><b>{k.replace('_', ' ').title()}:</b> {e(gl[k].get('meaning', ''))} "
            f"<i>{e(gl[k].get('example', ''))}</i></p>" for k in keys))
    h.append(f"<p style='color:#666;font-size:12px'>Data as of {e(res['as_of'])}. {DISCLAIMER}</p></div>")
    return "".join(h)


def plot_results(res, save_dir=None):
    """Allocation bars per goal + Monte Carlo outcome histogram for the first goal."""
    import os
    import matplotlib.pyplot as plt
    rows = res["goals"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    bottom = [0] * len(rows)
    for c in ("equity", "debt", "gold", "cash_fd"):
        vals = [r["alloc"][c] * 100 for r in rows]
        ax[0].bar([r["goal"]["name"] for r in rows], vals, bottom=bottom, label=c)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax[0].set_ylabel("% of money"); ax[0].set_title("Suggested allocation per goal"); ax[0].legend()
    r = rows[0]
    ax[1].hist(r["sim"]["final_values"], bins=50, alpha=.8)
    ax[1].axvline(r["sim"]["target_median"], color="red", ls="--", label="Target (inflation-adjusted)")
    ax[1].set_title(f"Possible outcomes: {r['goal']['name']}"); ax[1].set_xlabel("Value at goal date (Rs)"); ax[1].legend()
    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, "allocation_and_monte_carlo.png"), dpi=150)
    return fig


def build_ui(snapshot, assumptions, gloss_index=None, regime_bundle=None, llm=None, save_dir=None):
    """Interactive form. Call once in a notebook cell."""
    import ipywidgets as w
    from IPython.display import display, HTML, clear_output
    num = lambda d, v, **k: w.FloatText(description=d, value=v, style={"description_width": "150px"}, **k)
    income, expenses, emis = num("Monthly income", 80000), num("Monthly expenses", 40000), num("Monthly EMIs", 0)
    liquid, invest = num("Liquid savings", 100000), num("Existing investments", 0)
    deps = w.IntText(description="Dependents", value=1, style={"description_width": "150px"})
    stable = w.Dropdown(description="Income", options=[("Stable", True), ("Variable", False)], value=True)
    term = w.Checkbox(description="I have term life cover", value=False)
    health = w.Checkbox(description="I have health insurance", value=False)
    loan = num("Costliest loan rate % (0 = none)", 0)
    quiz = [w.Dropdown(description=f"Q{i+1}", options=[(t, s) for t, s in opts], value=opts[1][1],
                       layout=w.Layout(width="520px")) for i, (_, opts) in enumerate(QUIZ)]
    qlabels = [w.HTML(f"<b>{q}</b>") for q, _ in QUIZ]
    goal_boxes = []
    for i in range(3):
        goal_boxes.append((w.Text(description=f"Goal {i+1}", value="Home down payment" if i == 0 else ""),
                           num("Cost today (Rs)", 1500000 if i == 0 else 0), w.FloatText(description="Years", value=7 if i == 0 else 5),
                           w.Dropdown(description="Priority", options=["must", "nice"])))
    run = w.Button(description="Get my plan", button_style="success")
    out = w.Output()
    ask, askbtn, askout = w.Text(placeholder="Ask e.g. 'what is inflation?'", layout=w.Layout(width="400px")), \
        w.Button(description="Ask FinPath"), w.Output()
    state = {}

    def on_run(_):
        with out:
            clear_output()
            goals = [dict(name=n.value or f"Goal {i+1}", cost=c.value, years=y.value, priority=pr.value)
                     for i, (n, c, y, pr) in enumerate(goal_boxes) if c.value > 0]
            if not goals:
                print("Enter at least one goal with a cost above 0."); return
            prof = dict(income=income.value, expenses=expenses.value, emis=emis.value, liquid_savings=liquid.value,
                        investable=invest.value, dependents=deps.value, stable=stable.value, has_term=term.value,
                        has_health=health.value, loan_rate=loan.value / 100 if loan.value > 0 else None,
                        quiz=[q.value for q in quiz])
            res = run_pipeline(prof, goals, snapshot, assumptions, regime_bundle)
            text, src = explain(res["facts"], llm)
            state["facts"] = res["facts"]
            display(HTML(render_html(res, text, gloss_index)))
            print(f"(explanation source: {src})")
            display(plot_results(res, save_dir))

    def on_ask(_):
        with askout:
            clear_output()
            if gloss_index is None:
                print("Glossary not loaded."); return
            txt, src = answer(ask.value, gloss_index, state.get("facts"), llm)
            display(HTML(f"<p>{html.escape(txt).replace(chr(10), '<br>')}</p><small>({src})</small>"))

    run.on_click(on_run); askbtn.on_click(on_ask)
    form = [w.HTML("<h2>FinPath: Goal-Based Financial Guide</h2><p style='color:#666'>" + DISCLAIMER + "</p>"),
            income, expenses, emis, liquid, invest, deps, stable, term, health, loan, w.HTML("<h4>Risk quiz</h4>")]
    for lab, q in zip(qlabels, quiz):
        form += [lab, q]
    form.append(w.HTML("<h4>Goals (leave cost 0 to skip)</h4>"))
    for gb in goal_boxes:
        form.append(w.HBox(list(gb)))
    form += [run, out, w.HTML("<h4>Ask FinPath</h4>"), w.HBox([ask, askbtn]), askout]
    display(w.VBox(form))
