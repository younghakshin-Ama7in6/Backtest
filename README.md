# Backtest Lab

A personal portfolio backtesting site, similar to testfol.io, built with Streamlit.

**Portfolio Backtest**
- Compare up to 3 portfolios side by side
- Initial investment plus recurring contributions (weekly / monthly / quarterly / annually)
- Rebalancing (monthly / quarterly / annually / none); dividends reinvested or kept as cash
- Metrics: CAGR, IRR, volatility, max drawdown, longest drawdown, Sharpe, Sortino, best/worst year
- Charts: portfolio value (log scale optional), drawdowns, calendar-year returns, correlation matrix, CSV export

**Income → Growth**
- Keep principal in income assets (e.g. SGOV, DIVO) and route every payout into growth assets (e.g. QQQ)
- Compare against a lump-sum benchmark; monthly and yearly payout breakdown

**Weekday DCA**
- Buy the same dollar amount of one ticker every Monday vs. every Tuesday … vs. every Friday (weekly or every 2 weeks)
- Compare IRR, average cost per share and value per $1 invested; see how the gap evolves over time
- Year-by-year table showing which weekday had the cheapest average buy price

**Drawdown Monitor**
- Enter up to 12 tickers: current drop from all-time high, days since the high, distance from 52-week high
- Worst drawdown on record with peak, bottom and recovery dates; share of history spent below a prior high
- Underwater chart, full list of past drawdowns beyond a threshold, price vs. running high (total return or price only)

Data comes from Yahoo Finance via `yfinance`. Taxes and fees are not modeled. Past performance does not guarantee future results.

---

## Quick start: double-click

| OS | File |
|---|---|
| macOS | `Run Backtest (Mac).command` |
| Windows | `Run Backtest (Windows).bat` |

The first launch installs the required libraries (1–2 minutes). After that the site opens in your browser at `http://localhost:8501`.
The Terminal / Command Prompt window that opens is the server: **closing it stops the site**, so just minimize it.

**Security prompts on first launch**
- macOS: if you see "unidentified developer", go to **System Settings → Privacy & Security** and click **Open Anyway** (older macOS: right-click the file → Open).
- Windows: on "Windows protected your PC", click **More info → Run anyway**.

**Desktop shortcut**
- macOS: hold `Option + Command` and drag the file to the Desktop to create an alias.
- Windows: right-click the file → **Send to → Desktop (create shortcut)**.

## Run from a terminal

```bash
python3 -m pip install -r requirements.txt     # first time only
python3 -m streamlit run app.py
```
On Windows use `py` instead of `python3`.

## Deploy online (free, optional)

1. Sign in at share.streamlit.io with your GitHub account.
2. Click **Create app**, select this repository, branch `main`, file `app.py`, then **Deploy**.
3. You get a URL like `https://your-app.streamlit.app`. Every push to `main` redeploys automatically.

Check the app's sharing settings to control who can view it. Yahoo Finance occasionally rate-limits cloud servers; if data fails to load, retry after a minute.

## Project structure

```
app.py                  # the whole app (data, simulation, metrics, UI)
.streamlit/config.toml  # dark theme and UI settings
requirements.txt
Run Backtest (Mac).command
Run Backtest (Windows).bat
```
