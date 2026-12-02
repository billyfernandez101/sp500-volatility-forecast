"""S&P 500 Volatility Forecast: a Streamlit app.

Forecasts how much the S&P 500 is likely to move over the next trading day and the next month,
from the VIX and the 3-month VIX, corrected for the VIX's usual overstatement. The model is
re-estimated from FRED data each day. Out-of-sample results from 2021-2026 come from results.json
and backtest.csv, produced in the research notebook.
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
HIGH_INFLATION = 4.0
MARKET_TZ = "America/New_York"


def market_today():
    """Today's date in New York, where the market and the data releases are scheduled."""
    return pd.Timestamp.now(tz=MARKET_TZ).normalize().tz_localize(None)


# Chart colors: mid-tones that read on both light and dark backgrounds
BLUE, GRAY, RED, AMBER, GREEN = "#2f6db5", "#8f98a0", "#c0504d", "#c9932e", "#3f8f6b"
EVENT_COLORS = {"CPI report": AMBER, "Jobs report": GREEN, "Fed decision": RED}

EVENTS = {
    "cpi": {
        "name": "CPI report", "time": "8:30 AM ET",
        "what": "The Consumer Price Index, the government's main measure of inflation, published by "
                "the Bureau of Labor Statistics each month before the market opens.",
        "effect": "When inflation was above 4%, CPI days were about 60% more volatile than other days, "
                  "holding recent volatility fixed. When inflation was lower, they were about as volatile "
                  "as other days. The VIX usually prices most of the effect in advance.",
    },
    "jobs": {
        "name": "Jobs report", "time": "8:30 AM ET",
        "what": "The monthly Employment Situation report: jobs added, the unemployment rate, and wage "
                "growth. Usually released on the first Friday of the month.",
        "effect": "Jobs report days were about 12% more volatile than other days, holding recent "
                  "volatility fixed, though the estimate isn't statistically significant.",
    },
    "fomc": {
        "name": "Fed decision", "time": "2:00 PM ET",
        "what": "The Federal Reserve's interest rate decision, announced at 2 PM on the second day of each "
                "of its eight scheduled meetings a year, followed by the Fed Chair's press conference.",
        "effect": "Fed decision days were about 18% more volatile than other days, holding recent "
                  "volatility fixed, though the estimate isn't statistically significant.",
    },
}
# Scheduled Fed decision days (the day of the 2 PM statement). Used for the history chart, and as a
# fallback for upcoming dates if the Fed's calendar page can't be read.
FOMC_KNOWN = """
2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14
2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13
2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09
2027-01-27 2027-03-17 2027-04-28
""".split()

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem;}
div[data-testid="stMarkdownContainer"] p.hero {font-size: 1.35rem !important; line-height: 1.45; margin: 0.4rem 0 0.2rem;}
@media (max-width: 640px) {
  .block-container {padding-left: 1rem; padding-right: 1rem; padding-top: 1.25rem;}
  h1 {font-size: 1.65rem !important;}
  h3 {font-size: 1.15rem !important;}
  div[data-testid="stMarkdownContainer"] p.hero {font-size: 1.15rem !important;}
  [data-testid="stMetricValue"] {font-size: 1.6rem;}
}
</style>
""", unsafe_allow_html=True)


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
    # Build everything on the S&P 500's own trading days. (Mixing in dates that only one series has
    # leaves gaps in the returns, and every gap blanks out the next 21 days of realized volatility.)
    d = pd.DataFrame(index=sp.index)
    d["close"] = sp

    def align(s):
        """Fill the occasional missing day with the previous value, but never past the series' last date."""
        out = s.reindex(d.index).ffill(limit=2)
        out[out.index > s.index.max()] = np.nan
        return out

    d["vix"], d["vix3m"] = align(vix), align(vix3m)
    d["ret"] = np.log(d["close"]).diff()
    v = (100 * d["ret"]) ** 2  # daily squared return, in squared percent
    d["y_day"] = v.shift(-1)
    d["y_month"] = v.rolling(21).mean().shift(-21)
    d["realized_21d"] = np.sqrt(252 * v.rolling(21, min_periods=18).mean())
    d["log_vix"] = np.log(d["vix"])
    d["slope"] = np.log(d["vix"]) - np.log(d["vix3m"])
    return d


@st.cache_data(ttl=3 * 3600)
def fit_models(d):
    """Poisson quasi-likelihood regressions of realized variance on the VIX and the term structure."""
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
    if slope is not None and "slope" in params:
        z = z + params["slope"] * slope
    return np.exp(z)


@st.cache_data(ttl=3 * 3600)
def range_coverage(d, models):
    """How often ranges built from the model's forecasts contained the actual close, 2016 to today."""
    ok = d.dropna(subset=["log_vix", "slope", "close"]).copy()
    sd = {"day": np.sqrt(predict(models["y_day"]["full"], ok["log_vix"], ok["slope"])) / 100,
          "month": np.sqrt(21 * predict(models["y_month"]["full"], ok["log_vix"], ok["slope"])) / 100}
    moves = {"day": np.log(ok["close"].shift(-1) / ok["close"]),
             "month": np.log(ok["close"].shift(-21) / ok["close"])}
    out = {}
    for h in ["day", "month"]:
        valid = moves[h].notna()
        for z in [1.0, 1.96]:
            out[f"{h}_{z}"] = float((moves[h][valid].abs() <= z * sd[h][valid]).mean())
    return out


@st.cache_data(ttl=6 * 3600)
def latest_inflation():
    obs = pd.DataFrame(fred_get("series/observations", series_id="CPIAUCSL",
                                observation_start="2015-01-01")["observations"])
    level = pd.Series(pd.to_numeric(obs["value"], errors="coerce").values,
                      index=pd.to_datetime(obs["date"]).dt.to_period("M"))
    yoy = (level.pct_change(12, fill_method=None) * 100).dropna()
    return float(yoy.iloc[-1]), yoy.index[-1]


def release_dates(release_id, keep, future):
    params = dict(release_id=release_id, realtime_start="1776-07-04", realtime_end="9999-12-31",
                  limit=10000, sort_order="asc",
                  include_release_dates_with_no_data="true" if future else "false")
    s = pd.Series(pd.to_datetime([x["date"] for x in fred_get("release/dates", **params)["release_dates"]]))
    s = s[s >= market_today()] if future else s[s >= "2016-01-01"]
    # The BLS posts minor updates a few days before (CPI) or after (jobs) some real reports
    grp = s.groupby(s.dt.to_period("M"))
    return list(grp.max() if keep == "last" else grp.min())


@st.cache_data(ttl=12 * 3600)
def fomc_dates():
    dates = set(pd.to_datetime(FOMC_KNOWN))
    try:
        html = http_session().get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
                                  timeout=(10, 45)).text
        months = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June",
                  "July", "August", "September", "October", "November", "December"], 1)}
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
                    dates.add(pd.Timestamp(int(y.group(1)), m, int(days[-1])))
    except Exception:
        pass
    return sorted(dates)


@st.cache_data(ttl=6 * 3600)
def event_calendar():
    """Past and upcoming scheduled events: CPI and jobs reports from FRED, Fed decisions from the Fed."""
    rows = [(d, "fomc") for d in fomc_dates()]
    for rid, key, keep in [(10, "cpi", "last"), (50, "jobs", "first")]:
        try:
            dates = set(release_dates(rid, keep, future=False)) | set(release_dates(rid, keep, future=True))
            rows += [(d, key) for d in dates]
        except Exception:
            pass
    return pd.DataFrame(rows, columns=["date", "event"]).drop_duplicates().sort_values("date").reset_index(drop=True)


def load_static():
    results = json.loads((APP_DIR / "results.json").read_text())
    backtest = pd.read_csv(APP_DIR / "backtest.csv", parse_dates=["date"])
    return results, backtest


def qlike(actual_vol, forecast_vol):
    y, f = (np.asarray(actual_vol) ** 2), (np.asarray(forecast_vol) ** 2)
    ratio = np.maximum(y, 1e-6) / f
    return ratio - np.log(ratio) - 1


# ---------------------------------------------------------------------------
# Small display helpers
# ---------------------------------------------------------------------------
def when(day, today):
    n = (day.normalize() - today).days
    return "today" if n == 0 else "tomorrow" if n == 1 else f"in {n} days"


def range_chart(low, close, high, fmt):
    """A band from low to high with the latest close marked, labeled underneath."""
    pad = (high - low) * 0.12
    scale = alt.Scale(domain=[low - pad, high + pad], zero=False)
    band_df = pd.DataFrame({"low": [low], "high": [high], "row": [0]})
    band = alt.Chart(band_df).mark_bar(color=BLUE, opacity=0.28, height=30, cornerRadius=4).encode(
        x=alt.X("low:Q", scale=scale, axis=None), x2="high:Q", y=alt.Y("row:O", axis=None))
    mid = alt.Chart(pd.DataFrame({"v": [close], "row": [0]})).mark_tick(color=BLUE, thickness=3, size=42).encode(
        x=alt.X("v:Q", scale=scale), y=alt.Y("row:O", axis=None))
    labels = pd.DataFrame({"v": [low, close, high], "row": [0, 0, 0],
                           "text": [f"{low:,.0f}", f"Close {close:,.0f}", f"{high:,.0f}"],
                           "align": ["left", "center", "right"]})
    texts = [alt.Chart(labels[labels["align"] == a]).mark_text(dy=32, fontSize=13, align=a,
             fontWeight="bold" if a != "center" else "normal", color=BLUE if a != "center" else GRAY).encode(
             x=alt.X("v:Q", scale=scale), y=alt.Y("row:O", axis=None), text="text:N")
             for a in ["left", "center", "right"]]
    return alt.layer(band, mid, *texts).properties(height=90)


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
    st.error("The market data service isn't responding right now. Refresh the page in a few minutes.")
    st.stop()

today = market_today()
market = d.dropna(subset=["vix", "close"])
last, as_of = market.iloc[-1], market.index[-1]
has_slope = not np.isnan(last["slope"])
spec = "full" if has_slope else "base"
slope_now = last["slope"] if has_slope else None
var_day = float(predict(models["y_day"][spec], last["log_vix"], slope_now))
var_month = float(predict(models["y_month"][spec], last["log_vix"], slope_now))
vol_day, vol_month = np.sqrt(252 * var_day), np.sqrt(252 * var_month)
stressed = bool(has_slope and last["slope"] > 0)

st.caption(f"Based on market data through the close on {as_of:%A, %B %-d, %Y}. Updates after each trading day.")
if len(pd.bdate_range(as_of, today)) > 4:
    st.warning(f"The latest market data is from {as_of:%B %-d}. FRED may be delayed, so the forecast "
               "could be out of date.")
tab_fc, tab_explore, tab_track, tab_about = st.tabs(["Forecast", "Explore", "Track record", "How it works"])

# ===== Forecast =====
with tab_fc:
    c_h, c_w = st.columns([1, 1])
    horizon = c_h.segmented_control("Horizon", ["Tomorrow", "Next month"], default="Tomorrow",
                                    key="horizon") or "Tomorrow"
    width = c_w.segmented_control("Range", ["Likely", "Wide"], default="Likely", key="width") or "Likely"
    z = 1.0 if width == "Likely" else 1.96
    sd = np.sqrt(var_day) / 100 if horizon == "Tomorrow" else np.sqrt(21 * var_month) / 100
    low, high = last["close"] * np.exp(-z * sd), last["close"] * np.exp(z * sd)
    chance = "about 2 in 3" if width == "Likely" else "about 19 in 20"
    target = "tomorrow" if horizon == "Tomorrow" else "in a month (21 trading days)"
    st.markdown(f"<p class='hero'>The S&amp;P 500 closed at <strong>{last['close']:,.0f}</strong>. "
                f"The model puts {chance} odds on it closing between <strong>{low:,.0f}</strong> and "
                f"<strong>{high:,.0f}</strong> {target}, a range of about "
                f"<strong>{(np.exp(z * sd) - 1) * 100:.1f}%</strong> either way.</p>",
                unsafe_allow_html=True)
    st.altair_chart(range_chart(low, last["close"], high, ",.0f"), width="stretch")
    cov = range_coverage(d, models)[f"{'day' if horizon == 'Tomorrow' else 'month'}_{z}"]
    st.caption(f"Applying today's model to every day since late 2016, ranges like this held on {cov:.0%} of days. "
               + ("Big surprises happen more often than a bell curve suggests, so wide ranges hold a little "
                  "less often than 19 in 20." if width == "Wide" else
                  "The range is centered on the latest close and says nothing about direction."))

    c1, c2, c3 = st.columns(3)
    c1.metric("Volatility, next day", f"{vol_day:.1f}%")
    c1.caption("Annualized, like the VIX")
    c2.metric("Volatility, next month", f"{vol_month:.1f}%")
    gap = last["vix"] - vol_month
    c2.caption(f"VIX: {last['vix']:.1f} ({abs(gap):.1f} points {'higher' if gap > 0 else 'lower'})")
    c3.metric("Market stress", ("Elevated" if stressed else "Normal") if has_slope else "Unknown")
    c3.caption(f"VIX {last['vix']:.1f} vs. 3-month VIX {last['vix3m']:.1f}" if has_slope
               else "3-month VIX unavailable today")
    with st.expander("Why is the forecast below the VIX?" if gap > 0 else "Why is the forecast above the VIX?"):
        st.write("The VIX is priced from options, and investors pay extra for protection against market "
                 "drops. So the VIX usually sits above the volatility that actually follows: from late 2016 "
                 "to 2026, it was higher about 84% of the time, by 3.6 points on average. The forecast "
                 "removes that premium using a regression on ten years of data. When the VIX is above the "
                 "3-month VIX, a sign of stress, the premium tends to shrink, so the forecast discounts the "
                 "VIX less." + ("" if gap > 0 else " Today the forecast is above the VIX, which is unusual. "
                 "It tends to happen when the VIX is very low or when markets are under stress."))
    if not has_slope:
        st.info("The 3-month VIX isn't available for today, so this forecast uses the VIX alone.")

    st.subheader("Coming up")
    try:
        cal = event_calendar()
        upcoming = cal[(cal["date"] >= today) & (cal["date"] <= today + pd.Timedelta(days=45))]
        feeds_ok = cal["event"].isin(["cpi", "jobs"]).any()
    except Exception:
        upcoming, feeds_ok = pd.DataFrame(columns=["date", "event"]), False
    if upcoming.empty:
        st.write("No scheduled releases found for the next six weeks.")
    else:
        st.markdown("\n".join(
            f"- **{r.date:%a, %b %-d}** ({when(r.date, today)}): {EVENTS[r.event]['name']}, {EVENTS[r.event]['time']}"
            for r in upcoming.itertuples()))
    if not feeds_ok:
        st.caption("CPI and jobs report dates can't be loaded right now, so only Fed decisions are listed.")
    try:
        infl, infl_month = latest_inflation()
        high_infl = infl > HIGH_INFLATION
        st.caption(f"Latest published inflation: {infl:.1f}% ({infl_month.strftime('%B %Y')}), "
                   f"{'above' if high_infl else 'below'} the {HIGH_INFLATION:.0f}% level where CPI reports "
                   f"have moved markets most.")
    except Exception:
        pass
    for key, e in EVENTS.items():
        with st.expander(f"What is a {e['name'].lower().replace('cpi', 'CPI').replace('fed', 'Fed')}?"):
            st.write(e["what"])
            st.write(e["effect"])

# ===== Explore =====
with tab_explore:
    st.subheader("History")
    period = st.segmented_control("Period", ["6 months", "1 year", "3 years", "All"], default="1 year",
                                  key="period") or "1 year"
    start = {"6 months": as_of - pd.DateOffset(months=6), "1 year": as_of - pd.DateOffset(years=1),
             "3 years": as_of - pd.DateOffset(years=3), "All": d.index.min()}[period]
    series_names = {"vix": "VIX", "forecast": "Forecast, next month", "realized_21d": "Realized, past month"}
    shown = st.multiselect("Lines", list(series_names.values()), default=list(series_names.values()),
                           key="lines")
    marks = st.multiselect("Mark scheduled events", list(EVENT_COLORS), default=[], key="marks",
                           placeholder="None")
    hist = d.loc[d.index >= start].dropna(subset=["vix"]).copy()
    ok = hist["slope"].notna()
    hist.loc[ok, "forecast"] = np.sqrt(252 * predict(models["y_month"]["full"], hist.loc[ok, "log_vix"],
                                                     hist.loc[ok, "slope"]))
    long = (hist.reset_index(names="date").melt(id_vars="date", value_vars=list(series_names),
                                                var_name="series", value_name="vol").dropna())
    long["series"] = long["series"].map(series_names)
    long = long[long["series"].isin(shown)]
    if not shown:
        st.info("Choose at least one line to show.")
    color = alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                      scale=alt.Scale(domain=list(series_names.values()), range=[GRAY, BLUE, RED]))
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(long).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y", labelOverlap="greedy", grid=False)))
    lines = base.mark_line(strokeWidth=1.6).encode(y=alt.Y("vol:Q", title="Annualized volatility (%)"),
                                                   color=color)
    points = base.mark_point(size=40, filled=True).encode(
        y="vol:Q", color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("date:T", format="%b %-d, %Y", title="Date"), alt.Tooltip("series:N", title="Line"),
                 alt.Tooltip("vol:Q", format=".1f", title="Volatility (%)")]).add_params(hover)
    rule = base.mark_rule(color=GRAY, strokeDash=[3, 3]).encode(
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0))).transform_filter(hover)
    layers = [lines, points, rule]
    if marks:
        try:
            cal = event_calendar()
            name_of = {k: v["name"] for k, v in EVENTS.items()}
            ev = cal.assign(kind=cal["event"].map(name_of))
            ev = ev[ev["kind"].isin(marks) & (ev["date"] >= start) & (ev["date"] <= as_of)]
            layers.insert(0, alt.Chart(ev).mark_rule(strokeWidth=1, opacity=0.45).encode(
                x="date:T", color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="bottom"),
                                            scale=alt.Scale(domain=list(EVENT_COLORS), range=list(EVENT_COLORS.values()))),
                tooltip=[alt.Tooltip("date:T", format="%a, %b %-d, %Y", title="Date"),
                         alt.Tooltip("kind:N", title="Event")]))
        except Exception:
            st.caption("Event dates are unavailable right now.")
    st.altair_chart(alt.layer(*layers).resolve_scale(color="independent").properties(height=300),
                    width="stretch")
    st.caption("The forecast line applies today's model to past VIX levels. For forecasts made without "
               "hindsight, see the Track record tab.")

    st.subheader("What if the VIX changed?")
    st.write("Move the sliders to see how the forecast responds to the VIX and the 3-month VIX.")
    s1, s2 = st.columns(2)
    vix_now = float(round(last["vix"], 1))
    vix3m_default = float(round(last["vix3m"], 1)) if has_slope else vix_now
    top = float(max(90.0, np.ceil(max(vix_now, vix3m_default) / 10) * 10 + 10))
    vix_in = s1.slider("VIX", 9.0, top, min(max(vix_now, 9.0), top), 0.5, key="vix_in")
    vix3m_in = s2.slider("3-month VIX", 9.0, top, min(max(vix3m_default, 9.0), top), 0.5, key="vix3m_in")
    sl = np.log(vix_in) - np.log(vix3m_in)
    wd = np.sqrt(252 * predict(models["y_day"]["full"], np.log(vix_in), sl))
    wm = np.sqrt(252 * predict(models["y_month"]["full"], np.log(vix_in), sl))
    w1, w2, w3 = st.columns(3)
    w1.metric("Next day", f"{wd:.1f}%", delta=f"{wd - vol_day:+.1f} vs. today", delta_color="off")
    w2.metric("Next month", f"{wm:.1f}%", delta=f"{wm - vol_month:+.1f} vs. today", delta_color="off")
    w3.metric("Typical daily move", f"{wd / np.sqrt(252):.1f}%")
    st.caption(f"In this scenario the VIX is {'above' if sl > 0 else 'below'} the 3-month VIX, "
               f"{'a sign of stress' if sl > 0 else 'the normal pattern'}. The next-month forecast is "
               f"{abs(vix_in - wm):.1f} points {'below' if vix_in > wm else 'above'} the VIX.")

# ===== Track record =====
with tab_track:
    results, backtest = load_static()
    st.write("Each month from January 2021 on, every model was re-estimated using only data available "
             "before that month, then used to forecast that month. These forecasts never saw the outcomes "
             "they were judged on.")
    lo_d, hi_d = backtest["date"].min().date(), backtest["date"].max().date()
    rng = st.slider("Dates", min_value=lo_d, max_value=hi_d, value=(lo_d, hi_d), format="MMM YYYY",
                    key="bt_range")
    bt = backtest[(backtest["date"].dt.date >= rng[0]) & (backtest["date"].dt.date <= rng[1])]
    if len(bt) < 20:
        st.write("Choose a longer stretch of time to see results.")
    else:
        q_model, q_vix = qlike(bt["actual"], bt["model"]).mean(), qlike(bt["actual"], bt["vix"]).mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Error vs. the VIX", f"{q_model / q_vix - 1:+.0%}")
        m1.caption("Change in forecast error; negative is better")
        m2.metric("VIX above what followed", f"{(bt['vix'] > bt['actual']).mean():.0%}")
        m2.caption(f"Average gap {(bt['vix'] - bt['actual']).mean():.1f} points")
        m3.metric("Model above what followed", f"{(bt['model'] > bt['actual']).mean():.0%}")
        m3.caption(f"Average gap {(bt['model'] - bt['actual']).mean():+.1f} points")
        long_bt = bt.melt(id_vars="date", value_vars=["actual", "model", "vix"], var_name="series", value_name="vol")
        long_bt["series"] = long_bt["series"].map({"actual": "What happened", "model": "This model", "vix": "VIX"})
        hover2 = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
        b2 = alt.Chart(long_bt).encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y", grid=False,
                                                                                    labelOverlap="greedy")))
        col2 = alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                         scale=alt.Scale(domain=["What happened", "This model", "VIX"], range=[RED, BLUE, GRAY]))
        chart2 = alt.layer(
            b2.mark_line(strokeWidth=1.3).encode(y=alt.Y("vol:Q", title="Next-month volatility (%)"), color=col2),
            b2.mark_point(size=35, filled=True).encode(
                y="vol:Q", color=col2, opacity=alt.condition(hover2, alt.value(1), alt.value(0)),
                tooltip=[alt.Tooltip("date:T", format="%b %-d, %Y", title="Forecast made"),
                         alt.Tooltip("series:N", title="Line"),
                         alt.Tooltip("vol:Q", format=".1f", title="Volatility (%)")]).add_params(hover2),
        ).properties(height=280)
        st.altair_chart(chart2, width="stretch")

    st.subheader("All models, full test period")
    h_choice = st.segmented_control("Forecast", ["Next day", "Next month"], default="Next month",
                                    key="h_choice") or "Next month"
    hk = "next_day" if h_choice == "Next day" else "next_month"
    names = {"Corrected VIX + term structure": "Corrected VIX + term structure (this site)",
             "VIX, corrected": "Corrected VIX", "HAR": "Past volatility (HAR)",
             "HAR + events + VIX": "HAR + events + VIX", "LightGBM": "Machine learning (LightGBM)",
             "HAR + events": "HAR + event calendar"}
    rows = []
    for m, label in names.items():
        r = results[hk]["models"][m]
        rows.append({"Model": label, "change": r["vs_raw_vix"],
                     "Significant at 5%": "Yes" if (r["p_vs_raw_vix"] or 1) < 0.05 else "No"})
    tbl = pd.DataFrame(rows)
    bars = alt.Chart(tbl).mark_bar(cornerRadius=2).encode(
        y=alt.Y("Model:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("change:Q", title="Change in error vs. the VIX", axis=alt.Axis(format="%")),
        color=alt.condition(alt.datum.change < 0, alt.value(BLUE), alt.value(GRAY)),
        tooltip=["Model:N", alt.Tooltip("change:Q", format="+.1%", title="Change vs. VIX"),
                 "Significant at 5%:N"]).properties(height=230)
    rule0 = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=GRAY).encode(x="x:Q")
    st.altair_chart(bars + rule0, width="stretch")
    st.caption(f"{results[hk]['period']}, {results[hk]['n_forecasts']:,} forecasts, scored with QLIKE. Bars to "
               f"the left of zero beat the raw VIX. The term structure's gain over the corrected VIX alone is "
               f"not statistically significant (p = {results[hk]['p_final_vs_corrected_vix']:.2f}).")

# ===== How it works =====
with tab_about:
    st.write("This site forecasts how volatile the S&P 500 will be over the next trading day and the next "
             "month. Volatility measures how much the market moves, in either direction, shown as an "
             "annualized percentage like the VIX.")
    with st.expander("How the forecast works", expanded=True):
        st.write("The VIX is the market's own estimate of volatility over the next month, priced from S&P 500 "
                 "options. Because investors pay extra for protection against drops, it usually overstates "
                 "the volatility that follows. The forecast corrects for that with a regression of realized "
                 "volatility on two inputs: the VIX and the gap between the VIX and the 3-month VIX. The gap "
                 "matters because the VIX's overstatement shrinks during stress. The model is re-estimated "
                 "each day on about ten years of data.")
        m = models["y_month"]["full"]
        st.caption(f"Current next-month model, estimated on {models['y_month']['n']:,} days through "
                   f"{models['y_month']['through']}: elasticity to the VIX {m['log_vix']:.2f}, term-structure "
                   f"coefficient {m['slope']:.2f}.")
    with st.expander("What the research found"):
        st.markdown(
            "- **Scheduled events move markets.** Holding recent volatility fixed, CPI reports released while "
            "inflation was above 4% raised volatility by about 60%. Jobs reports and Fed decisions raised it "
            "by roughly 10 to 20%, though not significantly.\n"
            "- **The VIX already prices most of the calendar.** Holding the VIX fixed, CPI's extra effect during "
            "high inflation falls by more than half and is no longer significant. Adding the calendar to the "
            "forecast did not improve accuracy out of sample.\n"
            "- **Simple corrections beat complex models.** Past-volatility models, the event calendar, and "
            "machine learning could not beat a corrected VIX out of sample. Adding the term structure helped "
            "at both horizons, though that last gain is not significant.")
    with st.expander("How it was tested"):
        st.write("Every model was tested walk-forward: each month from January 2021, it was re-estimated using "
                 "only earlier data, then used to forecast that month. Accuracy is scored with QLIKE, the "
                 "standard loss for volatility forecasts, and differences are tested with Diebold-Mariano tests.")
    with st.expander("Limitations"):
        st.markdown(
            "- The model's design was chosen after studying 2016 to 2026, so the test is not perfectly untouched.\n"
            "- Realized volatility is measured from daily closing prices, which miss moves within the day.\n"
            "- Ranges assume moves are symmetric and roughly bell-shaped. Big surprises happen more often "
            "than that.\n"
            "- The forecast says how much the market is likely to move, not which direction.")
    with st.expander("Data sources"):
        st.write("S&P 500 closing prices, the VIX, the 3-month VIX, CPI, and release dates come from FRED, the "
                 "Federal Reserve Bank of St. Louis. Fed meeting dates come from the Federal Reserve. The S&P "
                 "500 and VIX are the property of S&P Dow Jones Indices and Cboe.")

st.caption("For information and education only. Not investment advice.")
