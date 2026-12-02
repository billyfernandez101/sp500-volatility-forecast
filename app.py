"""S&P 500 Volatility Forecast: a Streamlit app.

Forecasts stock market volatility for the next trading day and the next month from the VIX and the
3-month VIX, corrected for the VIX's usual overstatement. The model is re-estimated from FRED data
each day. Out-of-sample results from 2021-2026 are read from results.json and backtest.csv.
"""

import json
import re
import warnings
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
import streamlit as st
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")  # Poisson quasi-likelihood on continuous data is intended
st.set_page_config(page_title="S&P 500 Volatility Forecast", layout="centered")

APP_DIR = Path(__file__).parent
FRED = "https://api.stlouisfed.org/fred"
ACCENT = "#1f4e79"
HIGH_INFLATION = 4.0
EVENT_INFO = {
    "cpi": ("CPI inflation report", "8:30 AM ET"),
    "jobs": ("Jobs report", "8:30 AM ET"),
    "fomc": ("Fed interest rate decision", "2:00 PM ET"),
}
# Scheduled Fed decision days, used if the Fed's calendar page can't be read
FOMC_FALLBACK = ["2026-12-09", "2027-01-27", "2027-03-17", "2027-04-28"]

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem;}
@media (max-width: 640px) {
  .block-container {padding-left: 1rem; padding-right: 1rem; padding-top: 1.25rem;}
  h1 {font-size: 1.65rem !important;}
  h3 {font-size: 1.15rem !important;}
  [data-testid="stMetricValue"] {font-size: 1.6rem;}
}
</style>
""", unsafe_allow_html=True)

ABOUT = """
### What this site does

This site forecasts how volatile the S&P 500 will be over the next trading day and the next month.
Volatility measures how much the market moves, in either direction. It's shown the same way the VIX
is: as an annualized percentage.

### How the forecast works

The VIX is the market's own estimate of volatility over the next month, priced from S&P 500 options.
It's informative, but it isn't a pure forecast. Because investors pay extra for protection against
market drops, the VIX usually sits above the volatility that actually follows. From late 2016 to 2026,
it was higher about 84% of the time, by an average of 3.6 points.

The forecast corrects for that. It's a regression of the volatility that actually followed on two
inputs: the VIX and the gap between the VIX and the 3-month VIX (the "term structure"). The gap
matters because the VIX's overstatement shrinks during market stress, when traders fear the next
few weeks more than the months after. The model is re-estimated each day on about ten years of data.

### What the research found

- **Scheduled events move markets.** Holding recent volatility fixed, CPI reports released while
  inflation was above 4% raised that day's volatility by about 60%. Jobs reports and Fed decisions
  raised it by roughly 10 to 20%, though those estimates are not statistically significant.
- **The VIX already prices most of the calendar.** Holding the VIX fixed, CPI's extra effect during
  high inflation falls by more than half and is no longer statistically significant. Adding the event
  calendar to the forecast did not improve accuracy out of sample.
- **Simple corrections beat complex models.** Models built from past volatility, the event calendar,
  and machine learning (LightGBM) could not beat a corrected VIX out of sample. Adding the term
  structure improved accuracy at both horizons, though that last gain is not statistically significant.

### Testing

Every model was tested "walk-forward": each month from January 2021 on, it was re-estimated using
only data available before that month, then used to forecast that month. Accuracy is scored with
QLIKE, the standard loss for volatility forecasts, and differences are tested for statistical
significance. The Track record tab has the results.

### Limitations

- Accuracy was measured using the VIX values that were available on each day, but the model's
  settings were chosen after studying 2016 to 2026, so the test is not perfectly untouched.
- Realized volatility is measured from daily closing prices, which miss moves within the day.
- The forecast says how much the market is likely to move, not which direction.
- This site is for information and education only. It is not investment advice.

### Data

S&P 500 closing prices, the VIX, the 3-month VIX, CPI, and release dates come from
[FRED](https://fred.stlouisfed.org), the Federal Reserve Bank of St. Louis. Fed meeting dates come
from the [Federal Reserve](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm).
The S&P 500 and VIX data are the property of their respective owners (S&P Dow Jones Indices and Cboe).
"""


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_resource
def http_session():
    s = requests.Session()
    retry = Retry(total=4, connect=4, read=4, backoff_factor=1.5,
                  status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers["User-Agent"] = "sp500-volatility-forecast (student project)"
    return s


def fred_key():
    try:
        return st.secrets["FRED_API_KEY"]
    except Exception:
        st.error("The FRED API key is missing. Add FRED_API_KEY in the app's secrets settings.")
        st.stop()


def fred_get(path, **params):
    r = http_session().get(f"{FRED}/{path}", timeout=(10, 45),
                           params={"api_key": fred_key(), "file_type": "json", **params})
    r.raise_for_status()
    return r.json()


def fred_series(series_id, start="2010-01-01"):
    obs = pd.DataFrame(fred_get("series/observations", series_id=series_id,
                                observation_start=start)["observations"])
    s = pd.Series(pd.to_numeric(obs["value"], errors="coerce").values, index=pd.to_datetime(obs["date"]))
    return s.dropna().rename(series_id)


@st.cache_data(ttl=3 * 3600, show_spinner="Loading market data")
def load_market():
    sp, vix, vix3m = fred_series("SP500"), fred_series("VIXCLS"), fred_series("VXVCLS")
    d = pd.DataFrame(index=sp.index.union(vix.index).sort_values())
    d["close"], d["vix"], d["vix3m"] = sp, vix, vix3m
    d = d[d.index >= sp.index.min()]
    d["ret"] = np.log(d["close"]).diff()
    v = (100 * d["ret"]) ** 2  # daily squared return, in squared percent
    d["y_day"] = v.shift(-1)
    d["y_month"] = v.rolling(21).mean().shift(-21)
    d["realized_21d"] = np.sqrt(252 * v.rolling(21).mean())
    d["log_vix"] = np.log(d["vix"])
    d["slope"] = np.log(d["vix"]) - np.log(d["vix3m"])
    return d


@st.cache_data(ttl=3 * 3600)
def fit_models(d):
    """Poisson quasi-likelihood regressions of realized variance on the VIX (and the term structure)."""
    out = {}
    for target in ["y_day", "y_month"]:
        data = d.dropna(subset=[target, "log_vix", "slope"])
        full = sm.GLM(data[target], sm.add_constant(data[["log_vix", "slope"]]),
                      family=sm.families.Poisson()).fit()
        base = sm.GLM(data[target], sm.add_constant(data[["log_vix"]]), family=sm.families.Poisson()).fit()
        out[target] = {"full": full.params.to_dict(), "base": base.params.to_dict(),
                       "n": int(len(data)), "through": f"{data.index.max():%b %-d, %Y}"}
    return out


def predict(params, log_vix, slope=None):
    z = params["const"] + params["log_vix"] * log_vix
    if slope is not None:
        z += params["slope"] * slope
    return np.exp(z)


@st.cache_data(ttl=6 * 3600)
def latest_inflation():
    obs = pd.DataFrame(fred_get("series/observations", series_id="CPIAUCSL",
                                observation_start="2015-01-01")["observations"])
    level = pd.Series(pd.to_numeric(obs["value"], errors="coerce").values,
                      index=pd.to_datetime(obs["date"]).dt.to_period("M"))
    yoy = (level.pct_change(12, fill_method=None) * 100).dropna()
    return float(yoy.iloc[-1]), yoy.index[-1]


def upcoming_release_dates(release_id, keep):
    sched = fred_get("release/dates", release_id=release_id, realtime_start="1776-07-04",
                     realtime_end="9999-12-31", include_release_dates_with_no_data="true",
                     limit=1000, sort_order="desc")["release_dates"]
    s = pd.Series(pd.to_datetime([x["date"] for x in sched])).sort_values()
    s = s[s >= pd.Timestamp.today().normalize()]
    # The BLS posts minor updates a few days before (CPI) or after (jobs) some real reports
    grp = s.groupby(s.dt.to_period("M"))
    return list(grp.max() if keep == "last" else grp.min())


@st.cache_data(ttl=12 * 3600)
def fomc_dates():
    try:
        html = http_session().get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
                                  timeout=(10, 45)).text
        months = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June",
                  "July", "August", "September", "October", "November", "December"], 1)}
        found = set()
        for block in re.split(r"(?=\d{4} FOMC Meetings)", html):
            y = re.match(r"(\d{4}) FOMC Meetings", block)
            if not y:
                continue
            for m_txt, d_txt in re.findall(r'fomc-meeting__month[^>]*>\s*<strong>([^<]+)</strong>.*?'
                                           r'fomc-meeting__date[^>]*>([^<]+)<', block, re.S):
                if "unscheduled" in d_txt.lower() or "notation" in d_txt.lower():
                    continue
                m_txt = m_txt.strip().split("/")[-1]
                m = months.get(m_txt) or {k[:3]: v for k, v in months.items()}.get(m_txt[:3])
                days = re.findall(r"\d+", d_txt)
                if m and days:
                    found.add(pd.Timestamp(int(y.group(1)), m, int(days[-1])))
        if found:
            return sorted(found)
    except Exception:
        pass
    return sorted(pd.to_datetime(FOMC_FALLBACK))


@st.cache_data(ttl=6 * 3600)
def upcoming_events():
    rows = []
    try:
        rows += [(d, "cpi") for d in upcoming_release_dates(10, keep="last")]
        rows += [(d, "jobs") for d in upcoming_release_dates(50, keep="first")]
    except Exception:
        pass
    today = pd.Timestamp.today().normalize()
    rows += [(d, "fomc") for d in fomc_dates() if d >= today]
    ev = pd.DataFrame(rows, columns=["date", "event"]).sort_values("date")
    return ev[ev["date"] <= today + pd.Timedelta(days=45)].reset_index(drop=True)


def load_static():
    results = json.loads((APP_DIR / "results.json").read_text())
    backtest = pd.read_csv(APP_DIR / "backtest.csv", parse_dates=["date"])
    return results, backtest


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("S&P 500 Volatility Forecast")
st.write("How much the stock market is likely to move, based on the VIX and corrected for its "
         "usual overstatement.")

try:
    d = load_market()
    models = fit_models(d)
except Exception:
    st.error("The market data service isn't responding right now. Please refresh in a few minutes.")
    st.stop()

last = d.dropna(subset=["vix"]).iloc[-1]
as_of = d.dropna(subset=["vix"]).index[-1]
has_slope = not np.isnan(last["slope"])
spec = "full" if has_slope else "base"
slope = last["slope"] if has_slope else None
var_day = predict(models["y_day"][spec], last["log_vix"], slope)
var_month = predict(models["y_month"][spec], last["log_vix"], slope)
vol_day, vol_month = np.sqrt(252 * var_day), np.sqrt(252 * var_month)
move_day = np.sqrt(var_day)  # typical size of one day's move, in percent
stressed = has_slope and last["slope"] > 0

st.caption(f"Based on market data through the close on {as_of:%A, %B %-d, %Y}. "
           "Updates after each trading day.")
tab_fc, tab_track, tab_about = st.tabs(["Forecast", "Track record", "How it works"])

with tab_fc:
    c1, c2, c3 = st.columns(3)
    c1.metric("Next trading day", f"{vol_day:.1f}%")
    c1.caption(f"A typical move of about {move_day:.1f}% up or down")
    c2.metric("Next month", f"{vol_month:.1f}%")
    c2.caption(f"VIX today: {last['vix']:.1f}")
    c3.metric("Market stress", "Elevated" if stressed else "Normal")
    c3.caption(f"VIX {last['vix']:.1f} vs. 3-month VIX {last['vix3m']:.1f}" if has_slope
               else "3-month VIX unavailable today")
    gap = last["vix"] - vol_month
    st.write(f"The next-month forecast is **{abs(gap):.1f} points {'below' if gap > 0 else 'above'}** the VIX. "
             + ("The VIX usually overstates the volatility that follows, because it includes a premium "
                "investors pay for protection." if gap > 0 else
                "That's unusual, since the VIX usually overstates what follows. It tends to happen when the VIX "
                "is very low, or when the term structure signals stress and the usual overstatement shrinks."))
    if not has_slope:
        st.info("The 3-month VIX isn't available for today, so this forecast uses the VIX alone.")

    st.subheader("Scheduled events")
    try:
        ev = upcoming_events()
        infl, infl_month = latest_inflation()
    except Exception:
        ev, infl, infl_month = pd.DataFrame(columns=["date", "event"]), None, None
    if ev.empty:
        st.write("No scheduled releases found for the next six weeks.")
    else:
        lines = [f"- **{r.date:%a, %b %-d}**: {EVENT_INFO[r.event][0]}, {EVENT_INFO[r.event][1]}"
                 for r in ev.itertuples()]
        st.markdown("\n".join(lines))
    if infl is not None:
        high = infl > HIGH_INFLATION
        st.caption(f"Latest published inflation: {infl:.1f}% for {infl_month.strftime('%B %Y')}, "
                   + ("above" if high else "below") + f" the {HIGH_INFLATION:.0f}% level where CPI reports have "
                   "moved markets most. " + ("In those periods, CPI days have been about 60% more volatile than "
                   "other days, though the VIX usually prices most of that in advance." if high else
                   "When inflation is lower, CPI days have been about as volatile as other days."))

    st.subheader("The past year")
    hist = d.loc[d.index >= as_of - pd.Timedelta(days=365)].dropna(subset=["vix"]).copy()
    ok = hist["slope"].notna()
    hist.loc[ok, "forecast"] = np.sqrt(252 * predict(models["y_month"]["full"], hist.loc[ok, "log_vix"],
                                                     hist.loc[ok, "slope"]))
    long = hist.reset_index(names="date").melt(id_vars="date", value_vars=["vix", "forecast", "realized_21d"],
                                              var_name="series", value_name="vol").dropna()
    long["series"] = long["series"].map({"vix": "VIX", "forecast": "Forecast, next month",
                                         "realized_21d": "Realized, past month"})
    chart = (alt.Chart(long).mark_line(strokeWidth=1.6).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y", labelOverlap="greedy", grid=False)),
        y=alt.Y("vol:Q", title="Annualized volatility (%)"),
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["VIX", "Forecast, next month", "Realized, past month"],
                                        range=["#9a9a9a", ACCENT, "#c0504d"])),
        tooltip=[alt.Tooltip("date:T", format="%b %-d, %Y"), "series:N",
                 alt.Tooltip("vol:Q", format=".1f", title="Volatility (%)")])
        .properties(height=260))
    st.altair_chart(chart, width="stretch")
    st.caption("The forecast line uses today's model, so it shows how the model reads past VIX levels. "
               "For a true out-of-sample test, see the Track record tab.")

with tab_track:
    results, backtest = load_static()
    st.write("Each month from January 2021 on, every model was re-estimated using only data available "
             "before that month, then used to forecast that month. These forecasts never saw the outcomes "
             "they were judged on.")
    long_bt = backtest.melt(id_vars="date", value_vars=["actual", "model", "vix"],
                            var_name="series", value_name="vol")
    long_bt["series"] = long_bt["series"].map({"actual": "What happened", "model": "This model",
                                               "vix": "VIX"})
    bt_chart = (alt.Chart(long_bt).mark_line(strokeWidth=1.3).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%Y", grid=False)),
        y=alt.Y("vol:Q", title="Next-month volatility (%)"),
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["What happened", "This model", "VIX"],
                                        range=["#333333", ACCENT, "#9a9a9a"])),
        tooltip=[alt.Tooltip("date:T", format="%b %-d, %Y"), "series:N",
                 alt.Tooltip("vol:Q", format=".1f", title="Volatility (%)")])
        .properties(height=260))
    st.altair_chart(bt_chart, width="stretch")

    names = {"VIX (raw)": "VIX, as is", "HAR": "Past volatility (HAR)", "HAR + events": "HAR + event calendar",
             "HAR + events + VIX": "HAR + events + VIX", "LightGBM": "Machine learning (LightGBM)",
             "VIX, corrected": "Corrected VIX", "Corrected VIX + term structure": "Corrected VIX + term structure (this site)"}
    rows = []
    for m, label in names.items():
        row = {"Model": label}
        for h, col in [("next_day", "Next day"), ("next_month", "Next month")]:
            r = results[h]["models"][m]
            row[col] = "—" if m == "VIX (raw)" else f"{r['vs_raw_vix']:+.1%}"
        rows.append(row)
    st.subheader("Forecast error compared with the VIX")
    st.dataframe(pd.DataFrame(rows).set_index("Model"), width="stretch")
    pd_day, pd_month = results["next_day"]["p_final_vs_corrected_vix"], results["next_month"]["p_final_vs_corrected_vix"]
    st.caption(f"Change in QLIKE forecast error relative to the raw VIX; negative is better. Next day: "
               f"{results['next_day']['period']}, {results['next_day']['n_forecasts']:,} forecasts. Next month: "
               f"{results['next_month']['period']}, {results['next_month']['n_forecasts']:,} forecasts. "
               f"The term structure's gain over the corrected VIX alone is not statistically significant "
               f"(p = {pd_day:.2f} next day, {pd_month:.2f} next month).")

with tab_about:
    st.markdown(ABOUT)
    m = models["y_month"]["full"]
    st.caption(f"Current next-month model, estimated on {models['y_month']['n']:,} days through "
               f"{models['y_month']['through']}: elasticity to the VIX {m['log_vix']:.2f}, "
               f"term-structure coefficient {m['slope']:.2f}.")

st.caption("For information and education only. Not investment advice.")
