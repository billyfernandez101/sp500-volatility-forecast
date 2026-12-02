"""Log the day's volatility forecasts (run each weekday by .github/workflows/log-forecast.yml).

Re-estimates the same model the website uses (the VIX and the 3-month VIX, corrected for the VIX's
usual overstatement), forecasts next-day and next-month volatility from the latest close, and appends
one row to forecasts/vol_forecasts.csv on the data branch. Running it twice on the same day is safe:
if the latest close is already logged, it does nothing.
"""
import argparse
import os
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm

warnings.filterwarnings("ignore")  # Poisson quasi-likelihood on continuous data is intended
FRED = "https://api.stlouisfed.org/fred"


def fred_series(series_id, key, start="2010-01-01"):
    for attempt in range(5):
        try:
            r = requests.get(f"{FRED}/series/observations", timeout=60, params={
                "series_id": series_id, "api_key": key, "file_type": "json", "observation_start": start})
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(20 * (attempt + 1))
    obs = pd.DataFrame(r.json()["observations"])
    s = pd.Series(pd.to_numeric(obs["value"], errors="coerce").values, index=pd.to_datetime(obs["date"]))
    return s.dropna()


def build(sp, vix, vix3m):
    """Same data preparation as the website: everything on the S&P 500's own trading days."""
    d = pd.DataFrame(index=sp.index)
    d["close"] = sp

    def align(s):
        out = s.reindex(d.index).ffill(limit=2)
        out[out.index > s.index.max()] = np.nan
        return out

    d["vix"], d["vix3m"] = align(vix), align(vix3m)
    v = (100 * np.log(d["close"]).diff()) ** 2
    d["y_day"] = v.shift(-1)
    d["y_month"] = v.rolling(21).mean().shift(-21)
    d["log_vix"] = np.log(d["vix"])
    d["slope"] = np.log(d["vix"]) - np.log(d["vix3m"])
    return d


def fit(d, target, cols):
    data = d.dropna(subset=[target] + cols)
    res = sm.GLM(data[target], sm.add_constant(data[cols]), family=sm.families.Poisson()).fit()
    return res.params, len(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="folder of the checked-out data branch")
    args = parser.parse_args()
    key = os.environ["FRED_API_KEY"]

    d = build(fred_series("SP500", key), fred_series("VIXCLS", key), fred_series("VXVCLS", key))
    latest = d.dropna(subset=["vix", "close"]).iloc[-1]
    as_of = d.dropna(subset=["vix", "close"]).index[-1]

    path = Path(args.out) / "forecasts" / "vol_forecasts.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and f"{as_of:%Y-%m-%d}" in set(pd.read_csv(path)["as_of_close"]):
        print(f"Forecasts for the {as_of:%Y-%m-%d} close are already logged. Nothing to do.")
        return

    has_slope = not np.isnan(latest["slope"])
    cols = ["log_vix", "slope"] if has_slope else ["log_vix"]
    row = {"logged_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
           "as_of_close": f"{as_of:%Y-%m-%d}", "sp500_close": round(float(latest["close"]), 2),
           "vix": float(latest["vix"]), "vix3m": None if not has_slope else float(latest["vix3m"]),
           "model": "VIX + term structure" if has_slope else "VIX only"}
    for target, label, days in [("y_day", "next_day", 1), ("y_month", "next_month", 21)]:
        params, n = fit(d, target, cols)
        z = params["const"] + params["log_vix"] * latest["log_vix"]
        if has_slope:
            z += params["slope"] * latest["slope"]
        var = float(np.exp(z))  # average daily variance, in squared percent
        row[f"{label}_vol"] = round(float(np.sqrt(252 * var)), 3)           # annualized, like the VIX
        row[f"{label}_typical_move_pct"] = round(float(np.sqrt(days * var)), 3)  # one standard deviation
        row[f"{label}_days_used"] = n

    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"Logged forecasts for the {as_of:%Y-%m-%d} close: next day {row['next_day_vol']:.1f}%, "
          f"next month {row['next_month_vol']:.1f}% (VIX {row['vix']:.1f}).")


if __name__ == "__main__":
    main()
