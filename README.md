# S&P 500 Volatility Forecast

Daily forecasts of how much the S&P 500 is likely to move over the next trading day and the next month, built on the VIX and corrected for its usual overstatement.

**[Live site]([https://your-app-name.streamlit.app](https://volatility-forecast.streamlit.app/))**

## The question

Stock prices are close to unpredictable, but how much they move is not: calm and turbulent periods tend to persist. The market already publishes its own forecast of volatility, the VIX. This project asks two questions. Do scheduled events like inflation reports and Fed decisions move markets? And can any model beat the VIX?

## Key findings

From S&P 500 data, December 2016 to December 2026:

- **The VIX overstates future volatility.** It was higher than the volatility that followed on 84% of days, by 3.6 points on average (95% CI 2.3 to 4.9). Investors pay extra for protection against crashes, and that premium is built into the VIX.
- **CPI reports matter, but only when inflation is high.** Holding recent volatility fixed, CPI days were about 60% more volatile than other days when inflation was above 4%, and no more volatile than usual otherwise. Jobs reports and Fed decisions had smaller effects that were not statistically significant.
- **The VIX already prices most of the calendar.** Holding the VIX fixed, CPI's extra effect during high inflation falls from 88% to 41% and is no longer significant. Adding the event calendar to a corrected VIX did not improve forecasts.
- **Simple corrections beat complex models.** Models built from past volatility, the event calendar, and machine learning (LightGBM) could not beat a VIX corrected for its premium.

## Results

Every model was tested walk-forward: each month from January 2021, it was re-estimated using only earlier data, then used to forecast that month. Forecasts are scored with QLIKE, the standard loss for volatility forecasts. The table shows each model's change in forecast error compared with the raw VIX (negative is better).

| Model | Next day | Next month |
|---|---|---|
| HAR (past volatility) | -5.7% | +3.3% |
| HAR + event calendar | -3.0% | +28.0% |
| HAR + events + VIX | -6.1% | +20.8% |
| LightGBM | -4.5% | +20.4% |
| Corrected VIX | -7.5% | -7.1% |
| **Corrected VIX + term structure (this site)** | **-8.6%** | **-10.6%** |

The final model's next-day improvement over the raw VIX is statistically significant (Diebold-Mariano p < 0.001); its next-month improvement is not (p = 0.27). Adding the term structure, the gap between the VIX and the 3-month VIX, improved on the corrected VIX at both horizons, but that gain is not statistically significant either.

## How the forecast works

The forecast is a regression of realized volatility on two inputs: the VIX and the gap between the VIX and the 3-month VIX. The gap matters because the VIX's overstatement shrinks during market stress, when traders fear the next few weeks more than the months after. The site re-estimates the model each day from FRED data and shows the result as a likely range for the S&P 500, along with the coming weeks' scheduled events.

## The website

- **Forecast:** a likely range for the S&P 500 tomorrow or over the next month, the typical move, a market-stress indicator, and upcoming CPI, jobs, and Fed dates
- **Explore:** an interactive history chart with optional event markers, and sliders to see how the forecast responds to the VIX
- **Track record:** the 2021-2026 out-of-sample forecasts, with statistics for any date range
- **How it works:** methods, findings, and limitations

## Daily logging

A GitHub Action (`log-forecast.yml`) re-estimates the model each weekday and saves that day's forecasts to `forecasts/vol_forecasts.csv` on the `data` branch. Over time this builds a live track record of forecasts made without hindsight.

## Repository contents

| File | Purpose |
|---|---|
| `app1.py` | The Streamlit website |
| `results.json` | Out-of-sample accuracy of every model |
| `backtest.csv` | Out-of-sample next-month forecasts, 2021-2026 |
| `log_forecast.py` | Script run by the daily logging action |
| `.github/workflows/log-forecast.yml` | Schedule for the daily logging |
| `.streamlit/config.toml` | Site colors |
| `requirements.txt` | Python packages |

To run the site locally, add a free FRED API key to `.streamlit/secrets.toml` as `FRED_API_KEY = "your-key"`, then:

```
pip install -r requirements.txt
streamlit run app1.py
```

## Limitations

- The model's design was chosen after studying 2016 to 2026, so the test period is not perfectly untouched. The daily logging provides a clean test going forward.
- Realized volatility is measured from daily closing prices, which miss moves within the day.
- The site's ranges assume moves are roughly bell-shaped, but large surprises happen more often than that.
- The forecast says how much the market is likely to move, not which direction.

## Data sources

- S&P 500 closing prices, the VIX, the 3-month VIX, CPI, and CPI and jobs report release dates: [FRED](https://fred.stlouisfed.org), Federal Reserve Bank of St. Louis
- Fed meeting dates: [Federal Reserve](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm)
- The S&P 500 and VIX are the property of S&P Dow Jones Indices and Cboe. This repository stores model results, not raw index data.

For information and education only. Not investment advice.
