"""Open-LLM explainer with a number guardrail and a template fallback.
The engine computes every number; the LLM only rewords them."""
import json
import re

DEFAULT_MODEL = "Qwen2.5-1.5B-Instruct"   # prefix with the Hugging Face org: Qwen/Qwen2.5-1.5B-Instruct
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def load_llm(model_name="Qwen/Qwen2.5-1.5B-Instruct"):
    """Returns a text-generation pipeline, or None (then templates are used)."""
    try:
        import torch
        from transformers import pipeline
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        return pipeline("text-generation", model=model_name, torch_dtype=dtype, device_map="auto")
    except Exception as e:
        print(f"[FinPath] LLM not loaded ({e}). Using template explanations.")
        return None


def _money(x):
    return f"Rs {x:,.0f}"


def _nums(text):
    return [float(m.replace(",", "")) for m in NUM.findall(str(text))]


def _collect(obj, bag):
    if isinstance(obj, dict):
        for v in obj.values():
            _collect(v, bag)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect(v, bag)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        bag.add(float(obj))
        if abs(obj) <= 1.5:
            bag.add(round(obj * 100, 1))      # 0.62 may be written as 62%
    elif isinstance(obj, str):
        bag.update(_nums(obj))


def check_numbers(text, facts):
    """Every number in `text` must exist in `facts` (within rounding). Returns (ok, bad_numbers)."""
    allowed = set()
    _collect(facts, allowed)
    bad = [x for x in _nums(text)
           if not any(abs(x - a) <= max(0.51, 0.005 * abs(a)) for a in allowed)]
    return (not bad), bad


def template_explanation(facts):
    """Deterministic plain-language explanation (also the fallback)."""
    out = [f"Economy snapshot (data as of {facts['as_of']}): inflation {facts['inflation']*100:.1f}%, "
           f"1-year FD real return {facts['real_fd_rate']*100:.1f}%, regime: {facts['regime']}."]
    for g in facts["goals"]:
        eq = g["alloc"].get("equity", 0) * 100
        t = (f"Goal '{g['name']}' in {g['years']} years: it costs {_money(g['target_today'])} today and may "
             f"cost about {_money(g['future_cost'])} by then because of inflation. You can put "
             f"{_money(g['sip_available'])} per month toward it; about {_money(g['sip_needed'])} would be "
             f"needed. Chance of reaching it: {g['prob']*100:.0f}%. Verdict: {g['verdict']}. "
             f"Suggested mix: about {eq:.0f}% shares, the rest in safer assets.")
        f = g.get("fixes") or {}
        if g["verdict"] != "Realistic" and f:
            bits = []
            if f.get("extra_monthly") is not None:
                bits.append(f"invest {_money(f['extra_monthly'])} more per month")
            if f.get("extra_years") is not None:
                bits.append(f"wait {f['extra_years']} more years")
            if f.get("reduced_target") is not None:
                bits.append(f"aim for about {_money(f['reduced_target'])} in today's money")
            if bits:
                t += " To make it realistic you could " + ", or ".join(bits) + "."
        out.append(t)
    return "\n\n".join(out)


def _generate(llm, system, user, max_new_tokens=250):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    out = llm(msgs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.3)[0]["generated_text"]
    return out[-1]["content"].strip() if isinstance(out, list) else str(out).strip()


SYSTEM = ("You explain money plans to beginners in simple English. Amounts are Indian rupees: write 'Rs' "
          "before the number, never '$'. Fields ending in per_month are monthly, not yearly. Use ONLY numbers "
          "that appear in the JSON and copy them exactly. Do not add new numbers, product names or guarantees. "
          "Mention the verdict word. No lists. Maximum 100 words.")


def _plain(g):
    """Clear, unit-labelled facts for one goal (helps small models avoid mixing things up)."""
    return {"goal_name": g["name"], "years_to_goal": g["years"], "cost_today_Rs": g["target_today"],
            "cost_after_inflation_Rs": g["future_cost"], "needed_per_month_Rs": g["sip_needed"],
            "can_invest_per_month_Rs": g["sip_available"], "chance_of_success_percent": round(g["prob"] * 100),
            "verdict": g["verdict"], "shares_percent": round(g["alloc"].get("equity", 0) * 100)}


def _text_ok(txt, ctx, g):
    """Numbers must match, no dollar signs, and the verdict must be stated."""
    ok, _ = check_numbers(txt, ctx)
    return ok and "$" not in txt and g["verdict"].lower() in txt.lower()


def explain(facts, llm=None):
    """Returns (text, source) where source is 'llm', 'template' or 'llm-rejected'."""
    tmpl = template_explanation(facts)
    if llm is None:
        return tmpl, "template"
    parts, rejected = [], False
    for g in facts["goals"]:
        ctx = {"as_of": facts["as_of"], "inflation_percent": round(facts["inflation"] * 100, 1),
               "real_fd_return_percent": round(facts["real_fd_rate"] * 100, 1), "goal": _plain(g)}
        txt = _generate(llm, SYSTEM, "Explain this goal result:\n" + json.dumps(ctx))
        ok = _text_ok(txt, ctx, g)
        if ok:
            parts.append(txt)
        else:
            rejected = True
            parts.append(template_explanation({**facts, "goals": [g]}).split("\n\n", 1)[1])
    head = template_explanation({**facts, "goals": []})
    return head + "\n\n" + "\n\n".join(parts), ("llm-rejected" if rejected else "llm")


def _syllables(w):
    return max(1, len(re.findall(r"[aeiouy]+", w.lower())))


def flesch(text):
    """Flesch reading ease (higher = easier). Used to compare template vs LLM text."""
    sents = max(1, len(re.findall(r"[.!?]+", text)))
    words = re.findall(r"[A-Za-z']+", text)
    if not words:
        return 0.0
    syl = sum(_syllables(w) for w in words)
    return round(206.835 - 1.015 * len(words) / sents - 84.6 * syl / len(words), 1)
