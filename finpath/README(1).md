# FinPath: Goal-Based Financial Guide for Beginners

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/COSMONAUTSONAR/finpath/blob/main/finpath/FinPath_Capstone.ipynb)

**Samsung Innovation Campus: AI Capstone Project**
Author: Rishabh Sharma

> Educational tool only. Not SEBI-registered investment advice. Returns are assumptions, not guarantees.

## What it does

Most beginners do not know when to use an FD and when to invest, or whether goals like a house or a child's education are realistic. FinPath takes a person's income, expenses, goals and timeline, combines them with current economic signals (inflation, repo rate, GDP growth), and returns:

1. **Safety-first checks:** emergency fund, insurance and costly loans.
2. **A risk level:** the lower of what the person is comfortable with and what they can afford.
3. **An asset mix per goal:** shorter goals get safer assets; economy rules add small, explained nudges.
4. **A verdict per goal:** Realistic, Stretch or Unrealistic, from 5,000 simulated futures, with fixes (invest more, wait longer, lower the target).
5. **Plain-language explanations:** every money word is explained, with examples using the person's own numbers.

## How it works

| Layer | Method |
|---|---|
| Economy engine | Rule table on inflation, repo rate, GDP growth and real FD return |
| Regime detection | KMeans on India's World Bank history (inflation, GDP growth, real interest rate) |
| Asset ranking | Weighted Sum Model with min-max scaled features |
| Goal verdict | Monte Carlo simulation (5,000 runs) |
| Explanations | Open LLM (Qwen2.5-1.5B-Instruct, Hugging Face) with a number checker and a template fallback |
| Question answering | TF-IDF search over a 16-term glossary |
| Interface | ipywidgets form in Google Colab |

The AI model **never does the maths**. All numbers come from our own code, and any AI text containing a number we did not calculate (or a `$` sign) is rejected and replaced by template text.

Everything uses free tools: pandas, numpy, matplotlib, scikit-learn, ipywidgets, transformers. No paid APIs.

## Run it (Google Colab, free)

1. Click the **Open in Colab** badge above (or open `FinPath_Capstone.ipynb` in Colab).
2. Optional: choose *Runtime > Change runtime type > T4 GPU* for the AI model.
3. Choose *Runtime > Run all*.
4. In Step 15, fill in the form and press **Get my plan**.

The first run downloads the AI model (a few minutes). To skip it, set `USE_LLM = False` in Step 13; the project still works with template text.

## Project structure

```
finpath/
├── FinPath_Capstone.ipynb      Main notebook (19 steps)
├── requirements.txt
├── src/                        Project code
│   ├── finance.py              Inflation, SIP and future-value maths
│   ├── risk_profile.py         Risk quiz and safety checks
│   ├── economy_engine.py       Economy snapshot and allocation nudges
│   ├── allocation.py           Asset mix and surplus split
│   ├── instrument_wsm.py       Weighted asset scoring
│   ├── monte_carlo.py          Goal simulation, verdicts and fixes
│   ├── regime_kmeans.py        World Bank history and KMeans regimes
│   ├── llm_explainer.py        Open-LLM explainer and number checker
│   ├── retrieval_qa.py         "Ask FinPath" glossary search
│   └── ui.py                   Pipeline, report and widgets
├── data/                       Input files (see below)
├── test/                       50 automated tests
├── results/                    Charts and result tables from the notebook
└── docs/                       Presentation
```

If you open this repo and the project sits inside an extra `finpath/` folder, the notebook still works: its first cell detects this automatically.

## Data files

| File | Purpose |
|---|---|
| `data/market_snapshot.csv` | Today's repo rate, inflation, GDP growth and FD rates (in percent) |
| `data/assumptions.csv` | Expected return, volatility and scores for each asset type |
| `data/glossary.json` | 16 money terms with plain-language meaning and examples |
| `data/persona_test_cases.csv` | The 5 test people |
| `data/worldbank_india_cache.csv` | India's economy history, downloaded from the World Bank API |

**Important:** the economy numbers in `market_snapshot.csv` are placeholders until replaced with current values from the RBI and MOSPI websites. Update `as_of_date` too. Returns in `assumptions.csv` are rough assumptions.

## Tests

```
pip install pytest
python -m pytest test -q
```

Result: **50 passed**. The tests cover the money maths, allocations, simulation, the AI number checker and all 5 test people.

## Results

- **Five test personas** (fresh graduate, young couple, mid-career parent, pre-retiree, gig worker) produce different, sensible plans. Results are saved in `results/persona_results.csv`.
- **What-if tests** (inflation +2 points, returns -2 points) are in `results/sensitivity_results.csv`.
- **AI faithfulness** (share of AI explanations whose numbers all matched our calculations) rose from 20% to 40% after adding unit labels and a `$` check. Details are in `results/llm_evaluation.csv`.

## Limitations

- The economy rules are guidelines, not predictions.
- Returns are assumptions. The simulation cannot capture rare, large crashes.
- Economy numbers are typed in by hand and may be out of date. Always check the "data as of" date.
- Tax is simplified.
- The AI model only rewords our results. It is not a financial expert, and a small model can still word things poorly.
- The World Bank history ends at the latest published year.

## Future work

Live data feeds, more goals per person, regional languages, and testing with real users.
