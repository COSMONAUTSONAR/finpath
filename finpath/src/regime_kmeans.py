"""World Bank macro history (cached) + KMeans regime detection."""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Verify these codes on data.worldbank.org if a download returns nothing.
INDICATORS = {"inflation": "FP.CPI.TOTL.ZG", "gdp_growth": "NY.GDP.MKTP.KD.ZG", "real_rate": "FR.INR.RINR"}
FEATURES = ["inflation", "gdp_growth", "real_rate"]


def _fetch(code, country, start, end):
    import requests
    r = requests.get(f"https://api.worldbank.org/v2/country/{country}/indicator/{code}",
                     params={"format": "json", "per_page": 200, "date": f"{start}:{end}"}, timeout=20)
    r.raise_for_status()
    return {int(d["date"]): d["value"] for d in r.json()[1] if d["value"] is not None}


def load_worldbank(cache_path, country="IN", start=1990, end=2025, refresh=False):
    """Returns DataFrame (index=year) in DECIMALS. Uses the cache so it works offline."""
    if os.path.exists(cache_path) and not refresh:
        return pd.read_csv(cache_path, index_col=0)
    try:
        df = pd.DataFrame({k: _fetch(c, country, start, end) for k, c in INDICATORS.items()})
    except Exception as e:
        raise RuntimeError(f"World Bank download failed ({e}). Put a cached CSV at {cache_path}.")
    df = (df.sort_index().dropna() / 100)
    df.to_csv(cache_path)
    return df


def fit_regimes(df, k=3, seed=42):
    """Cluster years into k regimes and give them readable names."""
    if len(df) < k * 3:
        raise ValueError("Not enough history rows to cluster.")
    X = df[FEATURES].values
    sc = StandardScaler().fit(X)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(sc.transform(X))
    cent = pd.DataFrame(sc.inverse_transform(km.cluster_centers_), columns=FEATURES)
    names, left = {}, set(range(k))
    if k == 3:
        hi = int(cent["inflation"].idxmax()); names[hi] = "High-inflation years"; left.discard(hi)
        gr = max(left, key=lambda i: cent.loc[i, "gdp_growth"]); names[gr] = "Strong-growth years"; left.discard(gr)
        names[left.pop()] = "Slow / moderate years"
    else:
        names = {i: f"Regime {i}" for i in range(k)}
    out = df.copy()
    out["regime"] = [names[i] for i in km.labels_]
    return {"model": km, "scaler": sc, "names": names, "centers": cent.rename(index=names), "data": out}


def current_regime(bundle, inflation, gdp_growth, real_rate):
    """Which historical regime does today's economy resemble? (inputs are decimals)"""
    z = bundle["scaler"].transform(np.array([[inflation, gdp_growth, real_rate]]))
    return bundle["names"][int(bundle["model"].predict(z)[0])]
