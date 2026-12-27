"""
Backtest Lab — personal portfolio backtesting site (Streamlit)
==============================================================
Run:      streamlit run app.py
Install:  pip install -r requirements.txt

Modes
  1) Portfolio Backtest : compare up to 3 portfolios, contributions, rebalancing, dividends
  2) Income -> Growth   : hold an income portfolio, use its payouts to buy a growth portfolio
  3) Weekday DCA       : compare buying the same amount every Monday vs Tuesday … vs Friday
  4) Drawdown Monitor  : current drop from all-time high, max drawdown, recovery times, drawdown history
  5) Methodology

Data: Yahoo Finance (yfinance). Taxes and fees are not modeled. Past performance does not
guarantee future results.
"""

from datetime import date
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Backtest Lab", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

# ===========================================================================
# Theme
# ===========================================================================

PALETTE = ["#22d3ee", "#f59e0b", "#a78bfa", "#34d399", "#fb7185", "#94a3b8"]
BG, PANEL, BORDER = "#0b1220", "#111a2e", "#1e293b"
TEXT, MUTED = "#e2e8f0", "#8b9bb4"
POS, NEG = "#34d399", "#fb7185"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

#MainMenu, footer, .stDeployButton, [data-testid="stDecoration"] {{ display: none !important; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }}
h1, h2, h3, .bt-brand, .bt-title {{ font-family: 'Inter', sans-serif; letter-spacing: -0.01em; }}

section[data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
section[data-testid="stSidebar"] textarea {{ font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; }}
.bt-side-h {{ font: 600 0.68rem 'Inter', sans-serif; letter-spacing: 0.12em; color: {MUTED};
             text-transform: uppercase; margin: 1.1rem 0 0.35rem; }}

.bt-brand {{ font-size: 0.72rem; font-weight: 600; letter-spacing: 0.18em; color: {PALETTE[0]};
            text-transform: uppercase; }}
.bt-title {{ font-size: 1.75rem; font-weight: 700; color: {TEXT}; margin: 0.1rem 0 0.15rem; }}
.bt-sub {{ font: 400 0.82rem 'JetBrains Mono', monospace; color: {MUTED}; margin-bottom: 1.2rem; }}

.bt-grid {{ display: grid; gap: 12px; margin-bottom: 1.1rem;
           grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); }}
.bt-card {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; padding: 14px 16px; }}
.bt-card .k {{ font: 500 0.7rem 'Inter', sans-serif; color: {MUTED}; text-transform: uppercase;
              letter-spacing: 0.08em; }}
.bt-card .v {{ font: 600 1.45rem 'JetBrains Mono', monospace; color: {TEXT}; margin-top: 4px; }}
.bt-card .s {{ font: 400 0.78rem 'JetBrains Mono', monospace; color: {MUTED}; margin-top: 2px; }}

.bt-pf {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; padding: 12px 16px; }}
.bt-pf .name {{ font: 600 0.9rem 'Inter', sans-serif; color: {TEXT}; margin-bottom: 10px;
               display: flex; align-items: center; gap: 8px; }}
.bt-pf .dot {{ width: 9px; height: 9px; border-radius: 2px; display: inline-block; }}
.bt-pf .row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }}
.bt-pf .k {{ font: 500 0.64rem 'Inter', sans-serif; color: {MUTED}; text-transform: uppercase;
            letter-spacing: 0.08em; }}
.bt-pf .v {{ font: 600 1.02rem 'JetBrains Mono', monospace; color: {TEXT}; }}

.pos {{ color: {POS} !important; }}
.neg {{ color: {NEG} !important; }}

.bt-table-wrap {{ overflow-x: auto; border: 1px solid {BORDER}; border-radius: 10px; margin: 0.4rem 0 1rem; }}
table.bt-table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
table.bt-table th {{ background: {PANEL}; color: {MUTED}; font: 600 0.7rem 'Inter', sans-serif;
                     text-transform: uppercase; letter-spacing: 0.08em; text-align: right;
                     padding: 10px 14px; border-bottom: 1px solid {BORDER}; white-space: nowrap; }}
table.bt-table th:first-child, table.bt-table td:first-child {{ text-align: left; }}
table.bt-table td {{ font-family: 'JetBrains Mono', monospace; color: {TEXT}; text-align: right;
                     padding: 8px 14px; border-bottom: 1px solid rgba(30,41,59,0.6); white-space: nowrap; }}
table.bt-table td:first-child {{ font-family: 'Inter', sans-serif; color: {MUTED}; }}
table.bt-table tr:last-child td {{ border-bottom: none; }}
table.bt-table tr:hover td {{ background: rgba(34,211,238,0.04); }}

.bt-empty {{ border: 1px dashed {BORDER}; border-radius: 12px; padding: 48px 24px; text-align: center;
            color: {MUTED}; font-family: 'Inter', sans-serif; margin-top: 1rem; }}
.bt-empty b {{ color: {TEXT}; }}
.bt-note {{ font: 400 0.76rem 'Inter', sans-serif; color: {MUTED}; margin: -0.4rem 0 1rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ font-family: 'Inter', sans-serif; font-weight: 500; }}
</style>
""", unsafe_allow_html=True)

DD_DEFAULT_TICKERS = ["QLD", "QQQ", "VOO", "ANT", "SPCX", "NVDA", "IBIT", "TSLA", "PLTR", "GOOGL"]


def years_ago(n, today=None):
    """Same calendar day n years back (Feb 29 -> Feb 28)."""
    t = today or date.today()
    try:
        return t.replace(year=t.year - n)
    except ValueError:
        return t.replace(year=t.year - n, day=28)


FREQ = {"None": None, "Weekly": "W", "Monthly": "M", "Quarterly": "Q", "Annually": "Y"}


# ===========================================================================
# Data
# ===========================================================================

@st.cache_data(ttl=60 * 60 * 12, show_spinner=False)
def fetch_history(ticker: str) -> pd.DataFrame:
    """Full history: Close (split-adjusted, not dividend-adjusted) and cash dividends per share."""
    import yfinance as yf
    df = yf.Ticker(ticker).history(period="max", auto_adjust=False, actions=True)
    if df is None or df.empty:
        raise ValueError(f"No data found for '{ticker}'. Check the ticker symbol.")
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df = df[~df.index.duplicated(keep="last")]
    if "Dividends" not in df.columns:
        df["Dividends"] = 0.0
    return df[["Close", "Dividends"]].astype(float)


def load_panel(tickers, start, end):
    """Align all tickers to their common date range. Returns (close, div, notes)."""
    closes, divs, firsts = {}, {}, {}
    for t in tickers:
        h = fetch_history(t)
        closes[t], divs[t] = h["Close"], h["Dividends"]
        firsts[t] = h["Close"].first_valid_index()
    close = pd.DataFrame(closes).sort_index()
    div = pd.DataFrame(divs).sort_index().fillna(0.0)

    notes = []
    latest = max(firsts, key=firsts.get)
    begin = max(firsts[latest], pd.Timestamp(start))
    if firsts[latest] > pd.Timestamp(start):
        notes.append(f"Start date moved to {firsts[latest].date()}: earliest available data for {latest}.")
    close = close[(close.index >= begin) & (close.index <= pd.Timestamp(end))].ffill().dropna()
    div = div.reindex(close.index).fillna(0.0)
    if len(close) < 20:
        raise ValueError("Not enough overlapping data. Widen the date range or check the tickers.")
    return close, div, notes


def parse_weights(text):
    """'QQQ 60\\nSCHD 40' / 'QQQ:60, SCHD:40' / 'QQQ' -> {'QQQ': 0.6, 'SCHD': 0.4}"""
    weights = {}
    for part in text.replace(";", ",").replace("\n", ",").split(","):
        part = part.strip()
        if not part:
            continue
        for sep in (":", "\t", " "):
            if sep in part:
                tk, w = part.split(sep, 1) if sep != " " else part.rsplit(" ", 1)
                break
        else:
            tk, w = part, "1"
        tk = tk.strip().upper()
        try:
            w = float(w.strip().rstrip("%"))
        except ValueError:
            raise ValueError(f"Could not read the weight in '{part}'.")
        if w <= 0:
            raise ValueError(f"Weights must be positive: '{part}'.")
        weights[tk] = weights.get(tk, 0) + w
    if not weights:
        return {}
    s = sum(weights.values())
    return {k: v / s for k, v in weights.items()}


def period_mask(index, freq):
    """True on the first trading day of each week/month/quarter/year (excluding day 0)."""
    m = np.zeros(len(index), dtype=bool)
    if not freq:
        return m
    k = np.asarray(index.to_period(freq).astype(str))
    m[1:] = k[1:] != k[:-1]
    return m


# ===========================================================================
# Simulation
# ===========================================================================

def sim_portfolio(close, div, weights, initial, contrib, contrib_freq, rebal_freq, div_mode):
    tk = list(weights)
    w = np.array([weights[t] for t in tk])
    C, D = close[tk].to_numpy(), div[tk].to_numpy()
    idx = close.index
    T = len(idx)
    cmask = period_mask(idx, contrib_freq) if contrib > 0 else np.zeros(T, bool)
    rmask = period_mask(idx, rebal_freq)

    sh = initial * w / C[0]
    cash, invested = 0.0, float(initial)
    val, inv, flow, inc = np.empty(T), np.empty(T), np.zeros(T), np.zeros(T)
    for t in range(T):
        p = C[t]
        if t > 0:
            d = sh * D[t]
            ds = d.sum()
            if ds > 0:
                inc[t] = ds
                if div_mode == "reinvest":
                    sh = sh + d / p
                else:
                    cash += ds
            if cmask[t]:
                sh = sh + contrib * w / p
                invested += contrib
                flow[t] = contrib
            if rmask[t]:
                sh = (sh * p).sum() * w / p
        val[t] = (sh * p).sum() + cash
        inv[t] = invested
    return pd.DataFrame({"value": val, "invested": inv, "flow": flow, "income": inc}, index=idx)


def sim_income_growth(close, div, income_w, growth_w, capital, lag=3, yearly_rebal=False):
    """Income-portfolio payouts arrive as cash `lag` trading days after ex-date and buy the growth portfolio."""
    idx = close.index
    T = len(idx)
    it, gt = list(income_w), list(growth_w)
    wi = np.array([income_w[t] for t in it])
    wg = np.array([growth_w[t] for t in gt])
    Ci, Di = close[it].to_numpy(), div[it].to_numpy()
    Cg, Dg = close[gt].to_numpy(), div[gt].to_numpy()
    ymask = period_mask(idx, "Y") if yearly_rebal else np.zeros(T, bool)

    shi = capital * wi / Ci[0]
    shg = np.zeros(len(gt))
    arrive = np.zeros(T + lag + 1)
    inc_by = np.zeros((T, len(it)))
    rows = np.empty((T, 3))
    for t in range(T):
        if t > 0:
            d = shi * Di[t]
            if d.sum() > 0:
                inc_by[t] = d
                arrive[t + lag] += d.sum()
            dg = (shg * Dg[t]).sum()
            if dg > 0:
                arrive[t + lag] += dg
        if arrive[t] > 0:
            shg = shg + arrive[t] * wg / Cg[t]
            arrive[t] = 0.0
        if ymask[t]:
            shi = (shi * Ci[t]).sum() * wi / Ci[t]
        rows[t] = [(shi * Ci[t]).sum(), (shg * Cg[t]).sum(), arrive[t + 1:].sum()]
    df = pd.DataFrame(rows, columns=["income_value", "growth_value", "pending"], index=idx)
    df["value"] = df.sum(axis=1)
    return df, pd.DataFrame(inc_by, index=idx, columns=it)


# ===========================================================================
# Metrics
# ===========================================================================

def twr_index(res):
    v, f = res["value"].to_numpy(), res["flow"].to_numpy()
    r = np.zeros(len(v))
    r[1:] = (v[1:] - f[1:]) / v[:-1] - 1
    return pd.Series(np.cumprod(1 + r), index=res.index)


def xirr(dates, amounts):
    t0 = dates[0]
    ts = np.array([(d - t0).days / 365.25 for d in dates])
    a = np.array(amounts, dtype=float)
    if ts[-1] <= 0:
        return np.nan
    npv = lambda r: np.sum(a / (1 + r) ** ts)
    lo, hi = -0.99, 10.0
    flo, fhi = npv(lo), npv(hi)
    if np.sign(flo) == np.sign(fhi):
        return np.nan
    for _ in range(200):
        mid = (lo + hi) / 2
        fm = npv(mid)
        if np.sign(fm) == np.sign(flo):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


def longest_drawdown_days(dd):
    """Longest stretch (calendar days) spent below a prior high."""
    best, start = 0, None
    for d, v in dd.items():
        if v < 0 and start is None:
            start = d
        elif v >= 0 and start is not None:
            best = max(best, (d - start).days)
            start = None
    if start is not None:
        best = max(best, (dd.index[-1] - start).days)
    return best


def compute_metrics(res, rf=0.0):
    idx = twr_index(res)
    r = idx.pct_change().dropna()
    years = (res.index[-1] - res.index[0]).days / 365.25
    cagr = idx.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    vol = r.std() * np.sqrt(252)
    down = r[r < 0].std() * np.sqrt(252)
    ann = r.mean() * 252
    dd = idx / idx.cummax() - 1
    yearly = idx.resample("YE").last()
    yr = yearly.pct_change()
    yr.iloc[0] = yearly.iloc[0] / idx.iloc[0] - 1
    flows = res[res["flow"] > 0]
    dates = [res.index[0]] + list(flows.index) + [res.index[-1]]
    amts = [-res["invested"].iloc[0]] + list(-flows["flow"]) + [res["value"].iloc[-1]]
    return {
        "final": res["value"].iloc[-1], "invested": res["invested"].iloc[-1],
        "cagr": cagr, "irr": xirr(dates, amts), "vol": vol,
        "mdd": dd.min(), "mdd_date": dd.idxmin().date(), "dd_days": longest_drawdown_days(dd),
        "sharpe": (ann - rf) / vol if vol > 0 else np.nan,
        "sortino": (ann - rf) / down if down > 0 else np.nan,
        "best": yr.max(), "worst": yr.min(), "divs": res["income"].sum(),
        "_idx": idx, "_dd": dd, "_yr": yr,
    }


# ===========================================================================
# Formatting & components
# ===========================================================================

def pct(x, signed=False):
    if x is None or pd.isna(x):
        return "—"
    v = x * 100
    v = 0.0 if abs(v) < 0.005 else v
    return f"{v:+,.2f}%" if signed else f"{v:,.2f}%"


def num(x):
    return "—" if x is None or pd.isna(x) else f"{x:,.2f}"


def money(x):
    return "—" if x is None or pd.isna(x) else f"${x:,.0f}"


def money_short(x):
    if x is None or pd.isna(x):
        return "—"
    a = abs(x)
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"${x / div:,.2f}{suf}"
    return f"${x:,.0f}"


def sign_cls(x):
    if x is None or pd.isna(x) or abs(x) < 5e-5:
        return ""
    return "pos" if x > 0 else "neg"


METRIC_ROWS = [  # label, key, formatter, color by sign
    ("Final Value", "final", money, False),
    ("Total Contributed", "invested", money, False),
    ("CAGR (time-weighted)", "cagr", pct, True),
    ("IRR (money-weighted)", "irr", pct, True),
    ("Annual Volatility", "vol", pct, False),
    ("Max Drawdown", "mdd", pct, True),
    ("Max Drawdown Date", "mdd_date", str, False),
    ("Longest Drawdown", "dd_days", lambda d: f"{d:,} days", False),
    ("Sharpe Ratio", "sharpe", num, False),
    ("Sortino Ratio", "sortino", num, False),
    ("Best Year", "best", pct, True),
    ("Worst Year", "worst", pct, True),
    ("Dividends Received", "divs", money, False),
]


def metrics_table(mets, skip=()):
    head = "".join(f"<th>{escape(n)}</th>" for n in mets)
    body = []
    for label, key, f, colored in METRIC_ROWS:
        if key in skip:
            continue
        cells = "".join(
            f'<td class="{sign_cls(m[key]) if colored else ""}">{f(m[key])}</td>' for m in mets.values())
        body.append(f"<tr><td>{label}</td>{cells}</tr>")
    return table_html(f"<th>Metric</th>{head}", "".join(body))


def frame_table(df, fmt, colored=False, heat=False, index_label=""):
    head = f"<th>{escape(str(index_label))}</th>" + "".join(f"<th>{escape(str(c))}</th>" for c in df.columns)
    rows = []
    for i, r in df.iterrows():
        cells = []
        for v in r:
            style = ""
            if heat and not pd.isna(v):
                style = f' style="background: rgba(34,211,238,{0.08 + 0.42 * abs(v):.2f})"'
            cls = f' class="{sign_cls(v)}"' if colored else ""
            cells.append(f"<td{cls}{style}>{fmt(v)}</td>")
        rows.append(f"<tr><td>{escape(str(i))}</td>{''.join(cells)}</tr>")
    return table_html(head, "".join(rows))


def table_html(head, body):
    return f'<div class="bt-table-wrap"><table class="bt-table"><thead><tr>{head}</tr></thead>' \
           f'<tbody>{body}</tbody></table></div>'


def kpi_cards(items):
    """items: list of (label, value, sub, sub_class)"""
    html = "".join(
        f'<div class="bt-card"><div class="k">{escape(k)}</div><div class="v">{v}</div>'
        f'<div class="s {c}">{s}</div></div>' for k, v, s, c in items)
    st.markdown(f'<div class="bt-grid">{html}</div>', unsafe_allow_html=True)


def portfolio_cards(mets):
    blocks = []
    for i, (name, m) in enumerate(mets.items()):
        stats = [("CAGR", pct(m["cagr"]), sign_cls(m["cagr"])),
                 ("Max DD", pct(m["mdd"]), sign_cls(m["mdd"])),
                 ("Sharpe", num(m["sharpe"]), ""),
                 ("Final", money_short(m["final"]), "")]
        cells = "".join(f'<div><div class="k">{k}</div><div class="v {c}">{v}</div></div>' for k, v, c in stats)
        blocks.append(f'<div class="bt-pf"><div class="name"><span class="dot" '
                      f'style="background:{PALETTE[i % 6]}"></span>{escape(name)}</div>'
                      f'<div class="row">{cells}</div></div>')
    st.markdown(f'<div class="bt-grid" style="grid-template-columns: repeat(auto-fit, minmax(320px, 1fr))">'
                f'{"".join(blocks)}</div>', unsafe_allow_html=True)


def header(title, sub):
    st.markdown(f'<div class="bt-brand">Backtest Lab</div><div class="bt-title">{escape(title)}</div>'
                f'<div class="bt-sub">{sub}</div>', unsafe_allow_html=True)


def empty_state(msg):
    st.markdown(f'<div class="bt-empty">{msg}</div>', unsafe_allow_html=True)


def chart(fig, title, yfmt="$,.0f", log=False, height=440):
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=14, color=TEXT, family="Inter")),
        height=height, margin=dict(l=8, r=8, t=48, b=8), hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono, monospace", color=MUTED, size=11),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1,
                    font=dict(family="Inter", color=TEXT, size=12), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=BORDER, font=dict(family="JetBrains Mono", color=TEXT)),
    )
    fig.update_yaxes(tickformat=yfmt, gridcolor="rgba(148,163,184,0.10)", zeroline=False,
                     type="log" if log else "-", linecolor=BORDER)  # "-": auto, so category axes stay categories
    if log:  # label only 1-2-5 steps so minor ticks don't pile up
        fig.update_yaxes(tickformat=("$" if "$" in yfmt else "") + ",~g", dtick="D2")
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.06)", linecolor=BORDER, showspikes=True,
                     spikecolor=MUTED, spikethickness=1, spikedash="dot")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def side_h(text):
    st.markdown(f'<div class="bt-side-h">{text}</div>', unsafe_allow_html=True)


# ===========================================================================
# Sidebar: mode
# ===========================================================================

with st.sidebar:
    st.markdown(f'<div class="bt-brand" style="margin-top:-0.5rem">📈 Backtest Lab</div>',
                unsafe_allow_html=True)
    mode = st.radio("Mode", ["Portfolio Backtest", "Income → Growth", "Weekday DCA", "Drawdown Monitor",
                             "Methodology"],
                    label_visibility="collapsed")


# ===========================================================================
# Mode 1: Portfolio Backtest
# ===========================================================================

def run_portfolio_mode():
    with st.sidebar:
        with st.form("pf_form", border=False):
            side_h("Portfolios · one ticker per line: TICKER WEIGHT")
            defaults = [("Portfolio 1", "QQQ 60\nSCHD 40"), ("Portfolio 2", "VOO 100"), ("Portfolio 3", "")]
            pf_inputs = []
            for i, (n, t) in enumerate(defaults):
                with st.expander(n, expanded=i < 2):
                    name = st.text_input("Name", n, key=f"pf_name_{i}")
                    text = st.text_area("Holdings", t, height=96, key=f"pf_text_{i}",
                                        placeholder="e.g.\nQQQ 60\nSCHD 40")
                    pf_inputs.append((name.strip() or n, text))

            side_h("Period")
            start = st.date_input("Start", date(2015, 1, 1), min_value=date(1970, 1, 1), key="s1")
            end = st.date_input("End", date.today(), min_value=date(1970, 1, 1), key="e1")

            side_h("Cash flows")
            initial = st.number_input("Initial investment ($)", 0.0, 1e9, 10000.0, step=1000.0)
            c1, c2 = st.columns(2)
            contrib = c1.number_input("Contribution ($)", 0.0, 1e8, 0.0, step=100.0)
            contrib_freq = c2.selectbox("Every", ["Monthly", "Weekly", "Quarterly", "Annually"])

            side_h("Options")
            c1, c2 = st.columns(2)
            rebal = c1.selectbox("Rebalance", ["Annually", "Quarterly", "Monthly", "None"])
            div_mode = c2.selectbox("Dividends", ["Reinvest", "Keep as cash"])
            rf = st.number_input("Risk-free rate (%) for Sharpe", 0.0, 20.0, 0.0, step=0.25)
            run = st.form_submit_button("Run backtest  ▶", type="primary", width="stretch")

    if run:
        try:
            pfs = {}
            for name, text in pf_inputs:
                w = parse_weights(text)
                if w:
                    if name in pfs:
                        name = f"{name} ({len(pfs) + 1})"
                    pfs[name] = w
            if not pfs:
                raise ValueError("Enter holdings for at least one portfolio.")
            if initial <= 0 and contrib <= 0:
                raise ValueError("Set an initial investment or a periodic contribution.")
            if start >= end:
                raise ValueError("Start date must be before end date.")
            tickers = list(dict.fromkeys(t for w in pfs.values() for t in w))
            with st.spinner("Loading market data…"):
                close, div, notes = load_panel(tickers, start, end)
            if initial <= 0:
                notes.append("No initial investment: results start at the first contribution.")
            results = {}
            for name, w in pfs.items():
                res = sim_portfolio(close, div, w, initial, contrib, FREQ[contrib_freq], FREQ[rebal],
                                    "reinvest" if div_mode == "Reinvest" else "cash")
                if initial <= 0:
                    first = res.index[res["invested"] > 0][0]
                    res = res[res.index >= first].copy()
                    res.loc[res.index[0], "flow"] = 0.0
                results[name] = res
            st.session_state["pf"] = dict(results=results, close=close, div=div, notes=notes,
                                          rf=rf / 100, pfs=pfs)
        except Exception as e:
            st.session_state.pop("pf", None)
            st.error(str(e))

    S = st.session_state.get("pf")
    if not S:
        header("Portfolio Backtest", "Yahoo Finance data · dividends & splits modeled · pre-tax, no fees")
        empty_state("Set up to three portfolios in the sidebar and press <b>Run backtest</b>.<br>"
                    "Example: <code>QQQ 60</code> / <code>SCHD 40</code>")
        return

    results = S["results"]
    first = next(iter(results.values()))
    years = (first.index[-1] - first.index[0]).days / 365.25
    header("Portfolio Backtest",
           f"{first.index[0].date()} → {first.index[-1].date()} · {years:.1f} yrs · "
           f"{len(results)} portfolio{'s' if len(results) > 1 else ''}")
    for n in S["notes"]:
        st.info(n)

    mets = {n: compute_metrics(r, S["rf"]) for n, r in results.items()}
    portfolio_cards(mets)

    t1, t2, t3, t4, t5 = st.tabs(["Overview", "Drawdowns", "Annual Returns", "Correlation", "Holdings & Data"])

    with t1:
        log = st.toggle("Log scale", False, key="log1")
        fig = go.Figure()
        for i, (n, r) in enumerate(results.items()):
            fig.add_trace(go.Scatter(x=r.index, y=r["value"], name=n,
                                     line=dict(color=PALETTE[i % 6], width=2)))
        if first["flow"].sum() > 0:
            fig.add_trace(go.Scatter(x=first.index, y=first["invested"], name="Contributed",
                                     line=dict(color=MUTED, dash="dot", width=1.4)))
        chart(fig, "Portfolio value", log=log)
        st.markdown(metrics_table(mets), unsafe_allow_html=True)
        st.markdown('<div class="bt-note">CAGR is time-weighted (ignores the timing of contributions). '
                    'IRR is money-weighted (your actual annualized return given when money went in). '
                    'With no contributions they match.</div>', unsafe_allow_html=True)

    with t2:
        fig = go.Figure()
        for i, (n, m) in enumerate(mets.items()):
            fig.add_trace(go.Scatter(x=m["_dd"].index, y=m["_dd"], name=n, fill="tozeroy",
                                     line=dict(color=PALETTE[i % 6], width=1.2)))
        chart(fig, "Drawdown from previous high", yfmt=".0%", height=380)
        rows = {n: [pct(m["mdd"]), str(m["mdd_date"]), f"{m['dd_days']:,} days"] for n, m in mets.items()}
        dd_tbl = pd.DataFrame(rows, index=["Max drawdown", "Date of max drawdown", "Longest time underwater"])
        st.markdown(frame_table(dd_tbl, str), unsafe_allow_html=True)

    with t3:
        fig = go.Figure()
        for i, (n, m) in enumerate(mets.items()):
            fig.add_trace(go.Bar(x=m["_yr"].index.year, y=m["_yr"], name=n, marker_color=PALETTE[i % 6]))
        fig.update_layout(barmode="group", bargap=0.25)
        chart(fig, "Calendar-year returns", yfmt=".0%", height=380)
        tbl = pd.DataFrame({n: m["_yr"] for n, m in mets.items()})
        tbl.index = tbl.index.year
        st.markdown(frame_table(tbl.iloc[::-1], pct, colored=True, index_label="Year"), unsafe_allow_html=True)

    with t4:
        c, d = S["close"], S["div"]
        tr = ((c + d) / c.shift(1) - 1).dropna()
        st.markdown(frame_table(tr.corr(), lambda v: f"{v:.2f}", heat=True),
                    unsafe_allow_html=True)
        st.markdown('<div class="bt-note">Correlation of daily total returns (price + dividends).</div>',
                    unsafe_allow_html=True)

    with t5:
        hold = pd.DataFrame({n: {t: f"{w * 100:.1f}%" for t, w in pf.items()} for n, pf in S["pfs"].items()})
        st.markdown(frame_table(hold.fillna("—"), str, index_label="Ticker"), unsafe_allow_html=True)
        if any(m["divs"] > 0 for m in mets.values()):
            dv = pd.DataFrame({n: r["income"].resample("YE").sum() for n, r in results.items()})
            dv.index = dv.index.year
            st.markdown("**Dividends received by year**")
            st.markdown(frame_table(dv.iloc[::-1], money, index_label="Year"), unsafe_allow_html=True)
        csv = pd.concat({n: r[["value", "invested", "income"]] for n, r in results.items()}, axis=1)
        st.download_button("Download daily data (CSV)", csv.to_csv().encode("utf-8"),
                           "backtest_daily.csv", "text/csv")


# ===========================================================================
# Mode 2: Income -> Growth
# ===========================================================================

def run_income_mode():
    with st.sidebar:
        with st.form("ig_form", border=False):
            side_h("Income portfolio · principal")
            inc_text = st.text_area("Income holdings", "SGOV 75\nDIVO 25", height=96,
                                    label_visibility="collapsed")
            side_h("Growth portfolio · bought with payouts")
            gro_text = st.text_area("Growth holdings", "QQQ 100", height=72, label_visibility="collapsed")
            side_h("Benchmark · lump sum, dividends reinvested")
            bench = st.text_input("Benchmark", "VOO", label_visibility="collapsed")
            side_h("Period")
            s2 = st.date_input("Start", date(2020, 6, 1), min_value=date(1970, 1, 1), key="s2")
            e2 = st.date_input("End", date.today(), min_value=date(1970, 1, 1), key="e2")
            side_h("Settings")
            cap = st.number_input("Principal ($)", 1.0, 1e9, 200000.0, step=10000.0)
            lag = st.number_input("Ex-date → pay date (trading days)", 0, 10, 3)
            yreb = st.checkbox("Rebalance income portfolio annually", False)
            run = st.form_submit_button("Run backtest  ▶", type="primary", width="stretch")

    if run:
        try:
            iw, gw = parse_weights(inc_text), parse_weights(gro_text)
            if not iw or not gw:
                raise ValueError("Enter both an income and a growth portfolio.")
            if s2 >= e2:
                raise ValueError("Start date must be before end date.")
            btk = bench.strip().upper()
            tickers = list(dict.fromkeys(list(iw) + list(gw) + ([btk] if btk else [])))
            with st.spinner("Loading market data…"):
                close, div, notes = load_panel(tickers, s2, e2)
            df, income = sim_income_growth(close, div, iw, gw, cap, int(lag), yreb)
            bres = sim_portfolio(close, div, {btk: 1.0}, cap, 0, None, None, "reinvest") if btk else None
            st.session_state["ig"] = dict(df=df, income=income, bres=bres, btk=btk, notes=notes,
                                          cap=cap, iw=iw, gw=gw)
        except Exception as e:
            st.session_state.pop("ig", None)
            st.error(str(e))

    S = st.session_state.get("ig")
    if not S:
        header("Income → Growth", "Keep principal in income assets · route every payout into growth assets")
        empty_state("Define the income and growth portfolios in the sidebar and press <b>Run backtest</b>.<br>"
                    "Example: principal in <code>SGOV 75 / DIVO 25</code>, payouts buy <code>QQQ</code>.")
        return

    df, income, cap = S["df"], S["income"], S["cap"]
    years = (df.index[-1] - df.index[0]).days / 365.25
    il = " / ".join(f"{t} {w * 100:.0f}" for t, w in S["iw"].items())
    gl = " / ".join(f"{t} {w * 100:.0f}" for t, w in S["gw"].items())
    header("Income → Growth", f"{df.index[0].date()} → {df.index[-1].date()} · {years:.1f} yrs · "
                              f"{escape(il)} ⟶ {escape(gl)}")
    for n in S["notes"]:
        st.info(n)

    res = pd.DataFrame({"value": df["value"], "invested": cap, "flow": 0.0, "income": income.sum(axis=1)})
    m = compute_metrics(res)
    monthly = income.sum(axis=1).resample("MS").sum()
    monthly = monthly[monthly > 0]
    tot_inc = income.to_numpy().sum()
    tot_ret = m["final"] / cap - 1

    kpi_cards([
        ("Final value", money_short(m["final"]), pct(tot_ret, signed=True) + " total", sign_cls(tot_ret)),
        ("CAGR", pct(m["cagr"]), f"vol {pct(m['vol'])}", ""),
        ("Max drawdown", pct(m["mdd"]), str(m["mdd_date"]), ""),
        ("Avg monthly payout", money(monthly.mean()) if len(monthly) else "—",
         f"total {money(tot_inc)}", ""),
        ("Growth sleeve", money_short(df["growth_value"].iloc[-1]),
         f"from {money(tot_inc)} invested", ""),
    ])

    t1, t2, t3 = st.tabs(["Overview", "Payouts", "Data"])
    with t1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.index, y=df["income_value"], name="Income portfolio", stackgroup="a",
                                 line=dict(color="#3b82f6", width=0.6), fillcolor="rgba(59,130,246,0.45)"))
        fig.add_trace(go.Scatter(x=df.index, y=df["growth_value"] + df["pending"], name="Growth portfolio",
                                 stackgroup="a", line=dict(color=PALETTE[1], width=0.6),
                                 fillcolor="rgba(245,158,11,0.55)"))
        if S["bres"] is not None:
            fig.add_trace(go.Scatter(x=S["bres"].index, y=S["bres"]["value"], name=f"{S['btk']} lump sum",
                                     line=dict(color=PALETTE[0], width=1.6)))
        chart(fig, "Strategy value (income + growth)")
        tbl = {"Income → Growth": m}
        if S["bres"] is not None:
            tbl[f"{S['btk']} lump sum"] = compute_metrics(S["bres"])
        st.markdown(metrics_table(tbl, skip=("invested", "irr")), unsafe_allow_html=True)

    with t2:
        fig = go.Figure()
        for i, col in enumerate(income.columns):
            mm = income[col].resample("MS").sum()
            fig.add_trace(go.Bar(x=mm.index, y=mm, name=col, marker_color=PALETTE[i % 6]))
        fig.update_layout(barmode="stack", bargap=0.15)
        chart(fig, "Monthly payouts received", height=360)
        y = income.resample("YE").sum()
        y["Total"] = y.sum(axis=1)
        y.index = y.index.year
        st.markdown(frame_table(y.iloc[::-1], money, index_label="Year"), unsafe_allow_html=True)

    with t3:
        st.download_button("Download daily data (CSV)",
                           df.join(income.add_prefix("payout_")).to_csv().encode("utf-8"),
                           "income_growth_daily.csv", "text/csv")


# ===========================================================================
# Mode 3: Weekday DCA comparison
# ===========================================================================

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
WD_SHORT = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def weekday_buy_positions(idx, weekday, step_days=7):
    """Index positions of buys: every `step_days` on `weekday`; holidays roll to the next trading day."""
    first, last = idx[0], idx[-1]
    start = first + pd.Timedelta(days=(weekday - first.weekday()) % 7)
    targets = pd.date_range(start, last, freq=f"{step_days}D")
    pos = idx.searchsorted(targets)
    return np.unique(pos[pos < len(idx)])


def sim_dca_single(C, D, buy_pos, amount, reinvest=True):
    T = len(C)
    buy = np.zeros(T, bool)
    buy[buy_pos] = True
    sh, cash, invested = 0.0, 0.0, 0.0
    val, inv, bought = np.empty(T), np.empty(T), np.zeros(T)
    for t in range(T):
        if sh > 0 and D[t] > 0:
            if reinvest:
                sh += sh * D[t] / C[t]
            else:
                cash += sh * D[t]
        if buy[t]:
            bought[t] = amount / C[t]
            sh += bought[t]
            invested += amount
        val[t] = sh * C[t] + cash
        inv[t] = invested
    return val, inv, bought


def run_weekday_mode():
    with st.sidebar:
        with st.form("wd_form", border=False):
            side_h("Ticker")
            ticker = st.text_input("Ticker", "QQQ", label_visibility="collapsed")
            side_h("Purchase")
            c1, c2 = st.columns(2)
            amount = c1.number_input("Amount ($)", 1.0, 1e7, 100.0, step=50.0)
            every = c2.selectbox("Every", ["Week", "2 weeks"])
            dmode = st.selectbox("Dividends", ["Reinvest", "Keep as cash"], key="wd_div")
            side_h("Period")
            s3 = st.date_input("Start", date(2010, 1, 1), min_value=date(1970, 1, 1), key="s3")
            e3 = st.date_input("End", date.today(), min_value=date(1970, 1, 1), key="e3")
            run = st.form_submit_button("Run comparison  ▶", type="primary", width="stretch")

    if run:
        try:
            tk = ticker.strip().upper()
            if not tk:
                raise ValueError("Enter a ticker.")
            if s3 >= e3:
                raise ValueError("Start date must be before end date.")
            with st.spinner("Loading market data…"):
                close, div, notes = load_panel([tk], s3, e3)
            idx = close.index
            C, D = close[tk].to_numpy(), div[tk].to_numpy()
            step = 7 if every == "Week" else 14
            runs = {}
            for wd, name in enumerate(WD_SHORT):
                pos = weekday_buy_positions(idx, wd, step)
                val, inv, bought = sim_dca_single(C, D, pos, amount, dmode == "Reinvest")
                runs[name] = dict(val=pd.Series(val, index=idx), inv=pd.Series(inv, index=idx),
                                  bought=pd.Series(bought, index=idx), pos=pos)
            st.session_state["wd"] = dict(runs=runs, tk=tk, amount=amount, every=every, notes=notes)
        except Exception as e:
            st.session_state.pop("wd", None)
            st.error(str(e))

    S = st.session_state.get("wd")
    if not S:
        header("Weekday DCA", "Does the day of the week you buy on matter?")
        empty_state("Pick a ticker and a weekly amount in the sidebar, then press <b>Run comparison</b>.<br>"
                    "The same amount is bought every Monday, every Tuesday, … every Friday, and the five "
                    "results are compared.")
        return

    runs, tk = S["runs"], S["tk"]
    idx = next(iter(runs.values()))["val"].index
    years = (idx[-1] - idx[0]).days / 365.25
    header(f"Weekday DCA · {tk}",
           f"{idx[0].date()} → {idx[-1].date()} · {years:.1f} yrs · ${S['amount']:,.0f} every "
           f"{'week' if S['every'] == 'Week' else '2 weeks'}")
    for n in S["notes"]:
        st.info(n)

    # ---- per-weekday stats
    stats = {}
    for name, r in runs.items():
        buys = r["bought"][r["bought"] > 0]
        final, invested = r["val"].iloc[-1], r["inv"].iloc[-1]
        flows_d = list(buys.index) + [idx[-1]]
        flows_a = [-S["amount"]] * len(buys) + [final]
        stats[name] = dict(final=final, invested=invested, profit=final - invested,
                           ret=final / invested - 1, irr=xirr(flows_d, flows_a),
                           avg_cost=invested / buys.sum(), n=len(buys),
                           per_dollar=final / invested)
    irrs = pd.Series({k: v["irr"] for k, v in stats.items()})
    pdl = pd.Series({k: v["per_dollar"] for k, v in stats.items()})
    best, worst = irrs.idxmax(), irrs.idxmin()
    spread_pp = (irrs.max() - irrs.min()) * 100
    spread_val = (pdl.max() / pdl.min() - 1)

    # ---- by-year cheapest average cost
    yearly = {}
    for name, r in runs.items():
        b = r["bought"]
        amt = (b > 0) * S["amount"]
        g = pd.DataFrame({"amt": amt, "sh": b}).groupby(b.index.year).sum()
        yearly[name] = g["amt"] / g["sh"]
    ytab = pd.DataFrame(yearly).dropna()
    winners = ytab.idxmin(axis=1)
    wins = winners.value_counts().reindex(WD_SHORT, fill_value=0)

    kpi_cards([
        ("Best weekday", WEEKDAYS[WD_SHORT.index(best)], f"IRR {pct(irrs[best])}", "pos"),
        ("Worst weekday", WEEKDAYS[WD_SHORT.index(worst)], f"IRR {pct(irrs[worst])}", "neg"),
        ("IRR spread", f"{spread_pp:.2f} pp", "best minus worst, per year", ""),
        ("Ending value gap", pct(spread_val), "best vs worst, per $ invested", ""),
        ("Most years cheapest", f"{wins.idxmax()} · {wins.max()}/{len(ytab)}",
         "lowest average buy price", ""),
    ])

    t1, t2, t3 = st.tabs(["Summary", "Over time", "By year"])

    with t1:
        fig = go.Figure(go.Bar(
            x=WD_SHORT, y=irrs.reindex(WD_SHORT),
            marker_color=[PALETTE[0] if d == best else (NEG if d == worst else "#475569") for d in WD_SHORT],
            text=[pct(irrs[d]) for d in WD_SHORT], textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", color=TEXT)))
        lo, hi = irrs.min(), irrs.max()
        pad = max((hi - lo) * 0.8, 0.002)
        fig.update_yaxes(range=[lo - pad, hi + pad])
        chart(fig, "Annualized return (IRR) by purchase day — note the zoomed axis", yfmt=".2%", height=360)

        rows = [("Purchases", lambda s: f"{s['n']:,}", None),
                ("Total invested", lambda s: money(s["invested"]), None),
                ("Ending value", lambda s: money(s["final"]), None),
                ("Profit", lambda s: money(s["profit"]), None),
                ("Total return", lambda s: pct(s["ret"]), "ret"),
                ("IRR (annualized)", lambda s: pct(s["irr"]), "irr"),
                ("Average cost / share", lambda s: f"${s['avg_cost']:,.2f}", "avg_cost"),
                ("Value per $1 invested", lambda s: f"${s['per_dollar']:,.4f}", "per_dollar")]
        head = "<th>Metric</th>" + "".join(f"<th>{d}</th>" for d in WD_SHORT)
        body = []
        for label, f, key in rows:
            cells = []
            if key:
                col = pd.Series({d: stats[d][key] for d in WD_SHORT})
                good, bad = (col.idxmin(), col.idxmax()) if key == "avg_cost" else (col.idxmax(), col.idxmin())
            for d in WD_SHORT:
                cls = ""
                if key and good != bad:
                    cls = "pos" if d == good else ("neg" if d == bad else "")
                cells.append(f'<td class="{cls}">{f(stats[d])}</td>')
            body.append(f"<tr><td>{label}</td>{''.join(cells)}</tr>")
        st.markdown(table_html(head, "".join(body)), unsafe_allow_html=True)
        st.markdown('<div class="bt-note">Green = best, red = worst in each row. Buys execute at the close; '
                    'if the market is closed that day, the buy happens on the next trading day. '
                    'Purchase counts can differ by one or two because of start/end dates, so compare the '
                    'normalized rows (return, IRR, average cost, value per $1) rather than dollar totals.</div>', unsafe_allow_html=True)

    with t2:
        vals = pd.DataFrame({d: runs[d]["val"] for d in WD_SHORT})
        invs = pd.DataFrame({d: runs[d]["inv"] for d in WD_SHORT})
        ok = (invs > 0).all(axis=1)
        # sample at week end, once all five days have bought, so the line isn't a daily sawtooth
        per_dollar = (vals / invs)[ok].resample("W-FRI").last().dropna().iloc[4:]
        rel = per_dollar.div(per_dollar.mean(axis=1), axis=0) - 1
        fig = go.Figure()
        for i, d in enumerate(WD_SHORT):
            fig.add_trace(go.Scatter(x=rel.index, y=rel[d], name=d, line=dict(color=PALETTE[i], width=1.5)))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1, dash="dot"))
        chart(fig, "Each weekday vs. the 5-day average (value per $ invested)", yfmt=".2%", height=400)
        fig = go.Figure()
        for i, d in enumerate(WD_SHORT):
            fig.add_trace(go.Scatter(x=vals.index, y=vals[d], name=d, line=dict(color=PALETTE[i], width=1.4)))
        fig.add_trace(go.Scatter(x=invs.index, y=invs.mean(axis=1), name="Invested",
                                 line=dict(color=MUTED, dash="dot", width=1.2)))
        chart(fig, "Portfolio value — the five lines almost overlap", height=380)

    with t3:
        fig = go.Figure(go.Bar(x=WD_SHORT, y=wins.values, marker_color=PALETTE[0],
                               text=wins.values, textposition="outside",
                               textfont=dict(family="JetBrains Mono, monospace", color=TEXT)))
        chart(fig, f"Years in which each weekday had the lowest average buy price (of {len(ytab)})",
              yfmt="d", height=320)
        head = "<th>Year</th>" + "".join(f"<th>{d}</th>" for d in WD_SHORT) + "<th>Cheapest</th>"
        body = []
        for y, r in ytab.iloc[::-1].iterrows():
            lo_d, hi_d = r.idxmin(), r.idxmax()
            cells = "".join(
                f'<td class="{"pos" if d == lo_d else ("neg" if d == hi_d else "")}">${r[d]:,.2f}</td>'
                for d in WD_SHORT)
            body.append(f"<tr><td>{y}</td>{cells}<td>{lo_d}</td></tr>")
        st.markdown(table_html(head, "".join(body)), unsafe_allow_html=True)
        st.markdown('<div class="bt-note">Average price paid per share in each calendar year. '
                    'If the "cheapest" day keeps changing from year to year, there is no reliable weekday edge.'
                    '</div>', unsafe_allow_html=True)


# ===========================================================================
# Mode 4: Drawdown Monitor
# ===========================================================================

def drawdown_episodes(s):
    """Every peak -> trough -> recovery cycle in a value series. Ongoing drawdown has recovery=None."""
    vals, dates = s.to_numpy(), s.index
    eps = []
    peak_v, peak_i = vals[0], 0
    in_dd, trough_v, trough_i = False, vals[0], 0
    for i in range(1, len(vals)):
        v = vals[i]
        if v >= peak_v:
            if in_dd:
                eps.append((peak_i, trough_i, i, peak_v, trough_v))
                in_dd = False
            peak_v, peak_i = v, i
        elif not in_dd:
            in_dd, trough_v, trough_i = True, v, i
        elif v < trough_v:
            trough_v, trough_i = v, i
    if in_dd:
        eps.append((peak_i, trough_i, None, peak_v, trough_v))
    rows = []
    for p, t, r, pv, tv in eps:
        end = dates[r] if r is not None else dates[-1]
        rows.append({
            "peak": dates[p], "trough": dates[t], "recovery": dates[r] if r is not None else None,
            "depth": tv / pv - 1, "to_bottom": (dates[t] - dates[p]).days,
            "to_recover": (dates[r] - dates[t]).days if r is not None else None,
            "length": (end - dates[p]).days,
        })
    return pd.DataFrame(rows, columns=["peak", "trough", "recovery", "depth", "to_bottom", "to_recover", "length"])


def ticker_drawdown_stats(tk, h, start, total_return, threshold):
    h = h[h.index >= pd.Timestamp(start)] if start else h
    if len(h) < 5:  # new listings (e.g. a recent IPO) still show with a few weeks of data
        raise ValueError(f"Not enough data for {tk} in the selected period.")
    C, D = h["Close"], h["Dividends"]
    if total_return:
        s = ((C + D) / C.shift(1)).fillna(1.0).cumprod()
    else:
        s = C.copy()
    dd = s / s.cummax() - 1
    eps = drawdown_episodes(s)
    worst = eps.loc[eps["depth"].idxmin()] if len(eps) else None
    cur = dd.iloc[-1]
    ath_date = s.idxmax()
    # 52-week range on the actual (split-adjusted) price, the way quote pages show it
    yr = C[C.index > C.index[-1] - pd.Timedelta(days=365)]
    lo52, hi52 = yr.min(), yr.max()
    return {
        "ticker": tk, "series": s, "dd": dd, "close": C, "episodes": eps,
        "first": s.index[0], "last": s.index[-1], "price": C.iloc[-1],
        "ath_date": ath_date, "cur": cur,
        "days_since_ath": (s.index[-1] - ath_date).days,
        "off_52w": C.iloc[-1] / hi52 - 1,
        "lo52": lo52, "hi52": hi52, "up_52w": C.iloc[-1] / lo52 - 1,
        "pos52": (C.iloc[-1] - lo52) / (hi52 - lo52) if hi52 > lo52 else 1.0,
        "lo52_date": yr.idxmin(), "hi52_date": yr.idxmax(),
        "short52": (C.index[-1] - C.index[0]).days < 360,
        "mdd": dd.min(), "mdd_peak": worst["peak"] if worst is not None else None,
        "mdd_trough": worst["trough"] if worst is not None else None,
        "mdd_recovery": worst["recovery"] if worst is not None else None,
        "mdd_recover_days": worst["to_recover"] if worst is not None else None,
        "pct_rank": (dd <= cur).mean() if cur < 0 else 1.0,
        "underwater": (dd < 0).mean(),
        "n_10": int((eps["depth"] <= -0.10).sum()), "n_20": int((eps["depth"] <= -0.20).sum()),
        "n_thr": int((eps["depth"] <= -threshold).sum()),
    }


def fmt_date(d):
    return "—" if d is None or pd.isna(d) else str(pd.Timestamp(d).date())


def fmt_days(n):
    if n is None or pd.isna(n):
        return "—"
    n = int(n)
    return f"{n:,} d" if n < 365 else f"{n:,} d ({n / 365.25:.1f} y)"


def run_drawdown_mode():
    with st.sidebar:
        with st.form("dd_form", border=False):
            side_h("Tickers · one per line or comma-separated")
            tk_text = st.text_area("Tickers", "\n".join(DD_DEFAULT_TICKERS), height=240, label_visibility="collapsed")
            side_h("Period · default: last 5 years")
            s4 = st.date_input("Start", years_ago(5), min_value=date(1970, 1, 1), key="s4")
            full = st.checkbox("Use full history instead", False)
            side_h("Options")
            basis = st.selectbox("Basis", ["Total return (dividends reinvested)", "Price only"], key="dd_basis")
            thr = st.number_input("List drawdowns deeper than (%)", 1.0, 90.0, 10.0, step=1.0)
            run = st.form_submit_button("Check drawdowns  ▶", type="primary", width="stretch")

    if run:
        try:
            tickers = list(dict.fromkeys(
                t.strip().upper() for t in tk_text.replace("\n", ",").replace(" ", ",").split(",") if t.strip()))
            if not tickers:
                raise ValueError("Enter at least one ticker.")
            if len(tickers) > 12:
                raise ValueError("Up to 12 tickers at a time.")
            stats, errors = {}, []
            with st.spinner("Loading market data…"):
                for tk in tickers:
                    try:
                        stats[tk] = ticker_drawdown_stats(tk, fetch_history(tk), None if full else s4,
                                                          basis.startswith("Total"), thr / 100)
                    except Exception as e:
                        errors.append(str(e))
            if not stats:
                raise ValueError(" ".join(errors) or "No data.")
            st.session_state["dd"] = dict(stats=stats, errors=errors, basis=basis, thr=thr / 100)
        except Exception as e:
            st.session_state.pop("dd", None)
            st.error(str(e))

    S = st.session_state.get("dd")
    if not S:
        header("Drawdown Monitor", "How far is each ticker below its all-time high — and how bad has it been before?")
        empty_state("Enter tickers in the sidebar and press <b>Check drawdowns</b>.<br>"
                    "You'll see the current drop from the all-time high, the worst drawdown on record, "
                    "how long recoveries took, and every major drawdown in history.")
        return

    stats, thr = S["stats"], S["thr"]
    last = max(s["last"] for s in stats.values())
    header("Drawdown Monitor", f"as of {last.date()} · {escape(S['basis'].lower())} · {len(stats)} tickers")
    for e in S["errors"]:
        st.warning(e)

    # ---- cards
    blocks = []
    for i, (tk, s) in enumerate(stats.items()):
        cells = [("From ATH", pct(s["cur"]), sign_cls(s["cur"])),
                 ("Max DD", pct(s["mdd"]), "neg"),
                 ("Since ATH", f"{s['days_since_ath']:,} d", ""),
                 ("Price", f"${s['price']:,.2f}", "")]
        c = "".join(f'<div><div class="k">{k}</div><div class="v {cl}">{v}</div></div>' for k, v, cl in cells)
        blocks.append(f'<div class="bt-pf"><div class="name"><span class="dot" style="background:'
                      f'{PALETTE[i % 6]}"></span>{escape(tk)}</div><div class="row">{c}</div></div>')
    st.markdown(f'<div class="bt-grid" style="grid-template-columns: repeat(auto-fit, minmax(320px, 1fr))">'
                f'{"".join(blocks)}</div>', unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["Overview", "Underwater", "Drawdown history", "Price vs. high"])

    with t1:
        names = list(stats)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=names, y=[stats[n]["mdd"] for n in names], name="Worst on record",
                             marker_color="rgba(251,113,133,0.30)", width=0.6,
                             marker_line=dict(color=NEG, width=1)))
        fig.add_trace(go.Bar(x=names, y=[stats[n]["cur"] for n in names], name="Current",
                             marker_color=PALETTE[0], width=0.32,
                             text=[pct(stats[n]["cur"]) for n in names], textposition="outside",
                             textfont=dict(family="JetBrains Mono, monospace", color=TEXT)))
        fig.update_layout(barmode="overlay", bargap=0.35)
        chart(fig, "Current drawdown vs. worst drawdown on record", yfmt=".0%", height=380)

        # 52-week range: where today's price sits between the 52-week low (0%) and high (100%)
        rn = names[::-1]
        pos = [stats[n]["pos52"] for n in rn]
        hover = [f"<b>{escape(n)}</b><br>52w low ${stats[n]['lo52']:,.2f} ({fmt_date(stats[n]['lo52_date'])})"
                 f"<br>52w high ${stats[n]['hi52']:,.2f} ({fmt_date(stats[n]['hi52_date'])})"
                 f"<br>Now ${stats[n]['price']:,.2f} · {pct(stats[n]['up_52w'], signed=True)} from low"
                 f"{'<br>Less than a year of data' if stats[n]['short52'] else ''}" for n in rn]
        fig = go.Figure()
        fig.add_trace(go.Bar(y=rn, x=[1] * len(rn), orientation="h", width=0.32, showlegend=False,
                             marker_color="rgba(148,163,184,0.16)", hoverinfo="skip"))
        fig.add_trace(go.Bar(y=rn, x=pos, orientation="h", width=0.32, showlegend=False,
                             marker_color="rgba(34,211,238,0.35)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            y=rn, x=pos, mode="markers+text", showlegend=False,
            marker=dict(size=13, color=PALETTE[0], line=dict(color=BG, width=2)),
            text=[f"{p * 100:.0f}%" + ("*" if stats[n]["short52"] else "") for p, n in zip(pos, rn)],
            textposition="middle right", textfont=dict(family="JetBrains Mono, monospace", color=TEXT, size=12),
            hovertext=hover, hoverinfo="text"))
        fig.update_layout(barmode="overlay", hovermode="closest")
        fig.update_xaxes(range=[-0.02, 1.12], tickvals=[0, 0.5, 1], ticktext=["52-week low", "mid", "52-week high"],
                         showspikes=False)
        chart(fig, "Where the price sits in its 52-week range", yfmt="", height=70 + 36 * len(rn))
        if any(stats[n]["short52"] for n in names):
            st.markdown('<div class="bt-note">* Less than a year of trading: the range covers the time since '
                        'listing.</div>', unsafe_allow_html=True)

        rows = [
            ("Data from", lambda s: fmt_date(s["first"]), None),
            ("Last close", lambda s: f"${s['price']:,.2f}", None),
            ("All-time high date", lambda s: fmt_date(s["ath_date"]), None),
            ("Current drawdown", lambda s: pct(s["cur"]), "cur"),
            ("Days since all-time high", lambda s: fmt_days(s["days_since_ath"]), None),
            ("52-week range", lambda s: f"${s['lo52']:,.2f} – ${s['hi52']:,.2f}", None),
            ("Position in 52-week range", lambda s: f"{s['pos52'] * 100:.0f}%", None),
            ("Up from 52-week low", lambda s: pct(s["up_52w"]), "up_52w"),
            ("Off 52-week high", lambda s: pct(s["off_52w"]), "off_52w"),
            ("Current DD is worse than", lambda s: "at ATH" if s["cur"] >= 0 else
                f"{(1 - s['pct_rank']) * 100:.0f}% of days", None),
            ("Max drawdown", lambda s: pct(s["mdd"]), "mdd"),
            ("Max DD peak → bottom", lambda s: f"{fmt_date(s['mdd_peak'])} → {fmt_date(s['mdd_trough'])}", None),
            ("Max DD recovered on", lambda s: "not yet" if s["mdd_recovery"] is None or pd.isna(s["mdd_recovery"])
                else fmt_date(s["mdd_recovery"]), None),
            ("Bottom → recovery", lambda s: fmt_days(s["mdd_recover_days"]), None),
            ("Time spent below a prior high", lambda s: f"{s['underwater'] * 100:.0f}%", None),
            ("Drawdowns ≥ 10%", lambda s: f"{s['n_10']}", None),
            ("Drawdowns ≥ 20%", lambda s: f"{s['n_20']}", None),
        ]
        head = "<th>Metric</th>" + "".join(f"<th>{escape(n)}</th>" for n in names)
        body = []
        for label, f, key in rows:
            cells = "".join(f'<td class="{sign_cls(stats[n][key]) if key else ""}">{f(stats[n])}</td>'
                            for n in names)
            body.append(f"<tr><td>{label}</td>{cells}</tr>")
        st.markdown(table_html(head, "".join(body)), unsafe_allow_html=True)
        st.markdown('<div class="bt-note">"Current DD is worse than X% of days" compares today\'s drawdown with '
                    'every trading day in the ticker\'s history. Tickers keep their own history lengths, so '
                    'compare max drawdowns with care (an ETF launched in 2011 never saw 2008).</div>',
                    unsafe_allow_html=True)

    with t2:
        common = st.toggle("Align to common start date", False, key="dd_common")
        start_c = max(s["first"] for s in stats.values()) if common else None
        fig = go.Figure()
        for i, (tk, s) in enumerate(stats.items()):
            ser = s["series"]
            if start_c is not None:
                ser = ser[ser.index >= start_c]
                ddc = ser / ser.cummax() - 1
            else:
                ddc = s["dd"]
            fig.add_trace(go.Scatter(x=ddc.index, y=ddc, name=tk, line=dict(color=PALETTE[i % 6], width=1.3)))
        chart(fig, "Underwater chart — drop from the running high", yfmt=".0%", height=440)

    with t3:
        pick = st.selectbox("Ticker", list(stats), key="dd_pick_hist")
        eps = stats[pick]["episodes"]
        big = eps[eps["depth"] <= -thr].sort_values("depth").reset_index(drop=True)
        st.markdown(f"**{escape(pick)}** · {len(big)} drawdowns deeper than {thr * 100:.0f}% "
                    f"since {fmt_date(stats[pick]['first'])}")
        if len(big):
            head = ("<th>#</th><th>Peak</th><th>Bottom</th><th>Depth</th><th>Peak → bottom</th>"
                    "<th>Recovered</th><th>Bottom → recovery</th><th>Total length</th>")
            body = []
            for i, r in big.iterrows():
                rec = fmt_date(r["recovery"]) if r["recovery"] is not None and not pd.isna(r["recovery"]) \
                    else '<span class="neg">ongoing</span>'
                body.append(
                    f"<tr><td>{i + 1}</td><td>{fmt_date(r['peak'])}</td><td>{fmt_date(r['trough'])}</td>"
                    f'<td class="neg">{pct(r["depth"])}</td><td>{fmt_days(r["to_bottom"])}</td>'
                    f"<td>{rec}</td><td>{fmt_days(r['to_recover'])}</td><td>{fmt_days(r['length'])}</td></tr>")
            st.markdown(table_html(head, "".join(body)), unsafe_allow_html=True)
            rec_done = big["to_recover"].dropna()
            if len(rec_done):
                st.markdown(f'<div class="bt-note">Median time from bottom back to the old high: '
                            f'{fmt_days(rec_done.median())}. Longest: {fmt_days(rec_done.max())}.</div>',
                            unsafe_allow_html=True)
        else:
            st.info("No drawdowns that deep in this period. Lower the threshold in the sidebar.")

    with t4:
        pick = st.selectbox("Ticker", list(stats), key="dd_pick_price")
        s = stats[pick]
        log = st.toggle("Log scale", True, key="dd_log")
        ser = s["series"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ser.index, y=ser.cummax(), name="Running high",
                                 line=dict(color=MUTED, width=1, dash="dot")))
        fig.add_trace(go.Scatter(x=ser.index, y=ser, name=pick, line=dict(color=PALETTE[0], width=1.6),
                                 fill="tonexty", fillcolor="rgba(251,113,133,0.15)"))
        eps = s["episodes"]
        for _, r in eps[eps["depth"] <= -thr].iterrows():
            end = r["recovery"] if r["recovery"] is not None and not pd.isna(r["recovery"]) else ser.index[-1]
            fig.add_vrect(x0=r["peak"], x1=end, fillcolor="rgba(251,113,133,0.06)", line_width=0)
        title = "Growth of $1 (dividends reinvested)" if S["basis"].startswith("Total") else "Price"
        chart(fig, f"{title} vs. running high — shaded: drawdowns deeper than {thr * 100:.0f}%",
              yfmt="$,.2f" if not S["basis"].startswith("Total") else ",.2f", log=log, height=460)


# ===========================================================================
# Mode 5: Methodology
# ===========================================================================

def run_methodology():
    header("Methodology", "How the numbers are calculated")
    st.markdown("""
#### Entering portfolios
- One holding per line as `TICKER WEIGHT`, e.g. `QQQ 60`. Commas also work: `QQQ:60, SCHD:40`.
- Weights are normalized, so they don't need to add up to 100.
- Tickers use Yahoo Finance symbols (e.g. `005930.KS` for Samsung, `^GSPC` for the S&P 500 index).

#### Simulation
- Prices are split-adjusted closes; dividends are applied as cash on the ex-date.
- **Reinvest**: dividends buy more of the same holding. **Keep as cash**: dividends accumulate as cash
  (counted in value, not reinvested).
- Contributions and rebalancing happen on the first trading day of each week / month / quarter / year.
- Fractional shares are allowed. Taxes, commissions and bid–ask spreads are not modeled.
- **Income → Growth**: payouts from the income portfolio arrive as cash a few trading days after the
  ex-date and immediately buy the growth portfolio. Growth-portfolio dividends are reinvested.
- **Weekday DCA**: the same dollar amount buys one ticker every Monday, every Tuesday, … every Friday
  (or every other week). If the market is closed, the buy rolls to the next trading day.
- **Drawdown Monitor**: each ticker uses its full available history (or your start date). A drawdown starts
  when value falls below its previous high and ends when that high is regained. "Total return" includes
  reinvested dividends; "Price only" uses the split-adjusted closing price.

#### Metrics
- **CAGR** — time-weighted annual growth rate (strips out the effect of contributions).
- **IRR** — money-weighted annual return (XIRR) reflecting when each dollar was invested.
- **Volatility** — annualized standard deviation of daily returns.
- **Max drawdown** — largest peak-to-trough decline. **Longest drawdown** — longest time below a prior high.
- **Sharpe / Sortino** — annualized excess return divided by total / downside volatility.

#### Caveats
- The backtest starts when the **youngest** ticker in the comparison has data.
- Leveraged ETFs (QLD, TQQQ…) use their actual prices, so fees, financing costs and volatility decay are
  already included.
- Market data is cached for 12 hours. Past performance does not guarantee future results.
""")


if mode == "Portfolio Backtest":
    run_portfolio_mode()
elif mode == "Income → Growth":
    run_income_mode()
elif mode == "Weekday DCA":
    run_weekday_mode()
elif mode == "Drawdown Monitor":
    run_drawdown_mode()
else:
    run_methodology()
