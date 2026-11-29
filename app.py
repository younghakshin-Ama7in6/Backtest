# -*- coding: utf-8 -*-
"""
나만의 백테스트 사이트 (Streamlit)
================================
실행:  streamlit run app.py
필요:  pip install -r requirements.txt   (streamlit, yfinance, pandas, numpy, plotly)

탭 구성
  1) 포트폴리오 백테스트 : 최대 3개 포트폴리오 비교, 적립식 투자, 리밸런싱, 배당 재투자/현금
  2) 분배금 → 성장 전략  : 인컴 ETF 분배금으로 성장 ETF를 매수하는 전략
  3) 사용법

데이터: Yahoo Finance (yfinance). 세금·수수료 미반영. 과거 성과는 미래를 보장하지 않습니다.
"""

from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="나만의 백테스트", page_icon="📈", layout="wide")

COLORS = ["#1f5fbf", "#e08a2c", "#2e9e5b", "#8e44ad", "#c0392b", "#555555"]
FREQ_LABELS = {"없음": None, "매주": "W", "매월": "M", "분기": "Q", "매년": "Y"}


# ===========================================================================
# 데이터
# ===========================================================================

@st.cache_data(ttl=60 * 60 * 12, show_spinner=False)
def fetch_history(ticker: str) -> pd.DataFrame:
    """전체 기간의 Close(분할 조정, 배당 미조정)와 주당 배당금."""
    import yfinance as yf
    df = yf.Ticker(ticker).history(period="max", auto_adjust=False, actions=True)
    if df is None or df.empty:
        raise ValueError(f"'{ticker}' 데이터를 찾을 수 없습니다. 티커 철자를 확인하세요.")
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df = df[~df.index.duplicated(keep="last")]
    if "Dividends" not in df.columns:
        df["Dividends"] = 0.0
    return df[["Close", "Dividends"]].astype(float)


def load_panel(tickers, start, end):
    """여러 티커를 공통 기간으로 맞춘 (close, div) 반환 + 안내 메시지."""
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
        notes.append(f"{latest}의 데이터가 {firsts[latest].date()}부터 있어 시작일을 그날로 맞췄습니다.")
    close = close[(close.index >= begin) & (close.index <= pd.Timestamp(end))].ffill().dropna()
    div = div.reindex(close.index).fillna(0.0)
    if len(close) < 20:
        raise ValueError("공통 기간 데이터가 너무 짧습니다. 기간을 늘리거나 티커를 확인하세요.")
    return close, div, notes


def parse_weights(text):
    """'QQQ 60\\nSCHD 40' / 'QQQ:60, SCHD:40' / 'QQQ' → {'QQQ':0.6,'SCHD':0.4}"""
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
            raise ValueError(f"비중을 읽을 수 없습니다: '{part}'")
        if w <= 0:
            raise ValueError(f"비중은 0보다 커야 합니다: '{part}'")
        weights[tk] = weights.get(tk, 0) + w
    if not weights:
        return {}
    s = sum(weights.values())
    return {k: v / s for k, v in weights.items()}


def period_mask(index, freq):
    """각 기간(주/월/분기/년)의 첫 거래일 True (첫날 제외)."""
    m = np.zeros(len(index), dtype=bool)
    if not freq:
        return m
    key = {"W": index.to_period("W"), "M": index.to_period("M"),
           "Q": index.to_period("Q"), "Y": index.to_period("Y")}[freq]
    k = np.asarray(key.astype(str))
    m[1:] = k[1:] != k[:-1]
    return m


# ===========================================================================
# 시뮬레이션
# ===========================================================================

def sim_portfolio(close, div, weights, initial, contrib, contrib_freq, rebal_freq, div_mode):
    tk = list(weights)
    w = np.array([weights[t] for t in tk])
    C = close[tk].to_numpy()
    D = div[tk].to_numpy()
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
    """인컴 포트폴리오 분배금(현금) → lag 거래일 후 성장 포트폴리오 매수."""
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
    income = pd.DataFrame(inc_by, index=idx, columns=it)
    return df, income


# ===========================================================================
# 지표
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
        "최종 자산": res["value"].iloc[-1],
        "총 투자금": res["invested"].iloc[-1],
        "연평균 수익률(CAGR)": cagr,
        "돈 가중 수익률(IRR)": xirr(dates, amts),
        "연 변동성": vol,
        "최대 낙폭(MDD)": dd.min(),
        "MDD 날짜": dd.idxmin().date(),
        "샤프 비율": (ann - rf) / vol if vol > 0 else np.nan,
        "소르티노 비율": (ann - rf) / down if down > 0 else np.nan,
        "최고의 해": yr.max(),
        "최악의 해": yr.min(),
        "받은 배당 합계": res["income"].sum(),
        "_idx": idx, "_dd": dd, "_yr": yr,
    }


def fmt_table(mets):
    rows = {}
    for name, m in mets.items():
        rows[name] = {
            "최종 자산": f"${m['최종 자산']:,.0f}",
            "총 투자금": f"${m['총 투자금']:,.0f}",
            "연평균 수익률(CAGR)": pct(m["연평균 수익률(CAGR)"]),
            "돈 가중 수익률(IRR)": pct(m["돈 가중 수익률(IRR)"]),
            "연 변동성": pct(m["연 변동성"]),
            "최대 낙폭(MDD)": pct(m["최대 낙폭(MDD)"]),
            "MDD 날짜": str(m["MDD 날짜"]),
            "샤프 비율": num(m["샤프 비율"]),
            "소르티노 비율": num(m["소르티노 비율"]),
            "최고의 해": pct(m["최고의 해"]),
            "최악의 해": pct(m["최악의 해"]),
            "받은 배당 합계": f"${m['받은 배당 합계']:,.0f}",
        }
    return pd.DataFrame(rows)


def pct(x):
    if x is None or pd.isna(x):
        return "–"
    v = x * 100
    return f"{0.0 if abs(v) < 0.005 else v:,.2f}%"


def num(x):
    return "–" if x is None or pd.isna(x) else f"{x:,.2f}"


def base_layout(fig, title, yfmt="$,.0f", log=False, height=430):
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=16)), height=height,
        margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_yaxes(tickformat=yfmt, gridcolor="rgba(128,128,128,0.2)",
                     type="log" if log else "linear")
    fig.update_xaxes(gridcolor="rgba(128,128,128,0.2)")
    return fig


# ===========================================================================
# 화면
# ===========================================================================

st.title("📈 나만의 백테스트")
st.caption("Yahoo Finance 데이터 · 세금·수수료 미반영 · 과거 성과는 미래를 보장하지 않습니다.")

tab1, tab2, tab3 = st.tabs(["포트폴리오 백테스트", "분배금 → 성장 전략", "사용법"])

# ---------------------------------------------------------------- 탭 1
with tab1:
    with st.form("pf_form"):
        st.markdown("**포트폴리오** — 한 줄에 `티커 비중` 형식으로 입력하세요. 비워 두면 비교에서 빠집니다.")
        defaults = [("포트폴리오 1", "QQQ 60\nSCHD 40"), ("포트폴리오 2", "VOO 100"), ("포트폴리오 3", "")]
        cols = st.columns(3)
        pf_inputs = []
        for i, (c, (n, t)) in enumerate(zip(cols, defaults)):
            with c:
                name = st.text_input("이름", n, key=f"pf_name_{i}")
                text = st.text_area("티커 비중", t, height=140, key=f"pf_text_{i}")
                pf_inputs.append((name.strip() or f"포트폴리오 {i+1}", text))

        st.markdown("**설정**")
        a, b, c, d = st.columns(4)
        start = a.date_input("시작일", date(2015, 1, 1), min_value=date(1970, 1, 1), key="s1")
        end = b.date_input("종료일", date.today(), min_value=date(1970, 1, 1), key="e1")
        initial = c.number_input("초기 투자금 ($)", 0.0, 1e9, 10000.0, step=1000.0)
        contrib = d.number_input("정기 투자금 ($)", 0.0, 1e8, 0.0, step=100.0)
        a, b, c, d = st.columns(4)
        contrib_freq = a.selectbox("정기 투자 주기", ["매월", "매주", "분기", "매년"])
        rebal = b.selectbox("리밸런싱", ["매년", "분기", "매월", "없음"])
        div_mode = c.selectbox("배당", ["재투자", "현금으로 보관"])
        rf = d.number_input("무위험 수익률 (%, 샤프 계산용)", 0.0, 20.0, 0.0, step=0.25)
        log_scale = st.checkbox("로그 스케일로 보기", False)
        run1 = st.form_submit_button("백테스트 실행", type="primary", width="stretch")

    if run1:
        try:
            pfs = {}
            for name, text in pf_inputs:
                w = parse_weights(text)
                if w:
                    if name in pfs:
                        name = f"{name} ({len(pfs)+1})"
                    pfs[name] = w
            if not pfs:
                raise ValueError("최소 한 개의 포트폴리오에 티커를 입력하세요.")
            if initial <= 0 and contrib <= 0:
                raise ValueError("초기 투자금이나 정기 투자금 중 하나는 0보다 커야 합니다.")
            if start >= end:
                raise ValueError("시작일이 종료일보다 앞서야 합니다.")
            tickers = list(dict.fromkeys(t for w in pfs.values() for t in w))
            with st.spinner("데이터를 불러오는 중..."):
                close, div, notes = load_panel(tickers, start, end)
            if initial <= 0:
                notes.append("초기 투자금이 0이라 첫 정기 투자일부터 계산합니다.")
            results = {}
            for name, w in pfs.items():
                res = sim_portfolio(close, div, w, initial, contrib, FREQ_LABELS[contrib_freq],
                                    FREQ_LABELS[rebal], "reinvest" if div_mode == "재투자" else "cash")
                if initial <= 0:   # 첫 투자 전 구간 제거
                    first = res.index[res["invested"] > 0][0]
                    res = res[res.index >= first].copy()
                    res.loc[res.index[0], "flow"] = 0.0
                results[name] = res
            st.session_state["t1"] = dict(results=results, close=close, div=div, notes=notes,
                                          rf=rf / 100, log=log_scale, pfs=pfs)
        except Exception as e:
            st.session_state.pop("t1", None)
            st.error(f"오류: {e}")

    if "t1" in st.session_state:
        S = st.session_state["t1"]
        for n in S["notes"]:
            st.info(n)
        results = S["results"]
        mets = {n: compute_metrics(r, S["rf"]) for n, r in results.items()}
        first_res = next(iter(results.values()))
        st.markdown(f"**기간:** {first_res.index[0].date()} ~ {first_res.index[-1].date()}")

        st.dataframe(fmt_table(mets), width="stretch", height=458)
        st.caption("CAGR은 입출금 영향을 뺀 시간가중 수익률, IRR은 돈을 넣은 시점을 반영한 실제 연수익률입니다. "
                   "정기 투자가 없으면 두 값이 거의 같습니다.")

        fig = go.Figure()
        for i, (n, r) in enumerate(results.items()):
            fig.add_trace(go.Scatter(x=r.index, y=r["value"], name=n,
                                     line=dict(color=COLORS[i % 6], width=2)))
        if first_res["flow"].sum() > 0:
            fig.add_trace(go.Scatter(x=first_res.index, y=first_res["invested"], name="총 투자금",
                                     line=dict(color="#999999", dash="dash", width=1.5)))
        st.plotly_chart(base_layout(fig, "자산 추이", log=S["log"]), width="stretch")

        fig = go.Figure()
        for i, (n, m) in enumerate(mets.items()):
            fig.add_trace(go.Scatter(x=m["_dd"].index, y=m["_dd"], name=n, fill="tozeroy",
                                     line=dict(color=COLORS[i % 6], width=1.2)))
        st.plotly_chart(base_layout(fig, "낙폭 (고점 대비 하락률)", yfmt=".0%", height=320),
                        width="stretch")

        fig = go.Figure()
        for i, (n, m) in enumerate(mets.items()):
            yr = m["_yr"]
            fig.add_trace(go.Bar(x=yr.index.year, y=yr, name=n, marker_color=COLORS[i % 6]))
        fig.update_layout(barmode="group")
        st.plotly_chart(base_layout(fig, "연도별 수익률", yfmt=".0%", height=360),
                        width="stretch")

        with st.expander("연도별 수익률 표"):
            tbl = pd.DataFrame({n: m["_yr"] for n, m in mets.items()})
            tbl.index = tbl.index.year
            st.dataframe(tbl.map(pct), width="stretch")

        with st.expander("자산 간 상관관계 (일별 총수익률 기준)"):
            c, d = S["close"], S["div"]
            tr = (c + d) / c.shift(1) - 1
            st.dataframe(tr.dropna().corr().round(2), width="stretch")

        if any(m["받은 배당 합계"] > 0 for m in mets.values()):
            with st.expander("연도별 받은 배당"):
                dv = pd.DataFrame({n: r["income"].resample("YE").sum() for n, r in results.items()})
                dv.index = dv.index.year
                st.dataframe(dv.map(lambda x: f"${x:,.0f}"), width="stretch")

        csv = pd.concat({n: r[["value", "invested", "income"]] for n, r in results.items()}, axis=1)
        st.download_button("일별 데이터 CSV 다운로드", csv.to_csv().encode("utf-8-sig"),
                           "backtest_daily.csv", "text/csv")

# ---------------------------------------------------------------- 탭 2
with tab2:
    st.markdown("원금은 **인컴 포트폴리오**에 두고, 받은 분배금으로 **성장 포트폴리오**를 매수하는 전략입니다.")
    with st.form("ig_form"):
        a, b, c = st.columns(3)
        inc_text = a.text_area("인컴 포트폴리오 (원금)", "SGOV 75\nDIVO 25", height=120)
        gro_text = b.text_area("성장 포트폴리오 (분배금으로 매수)", "QQQ 100", height=120)
        bench = c.text_input("비교 벤치마크 (일시 투자, 배당 재투자)", "VOO")
        a, b, c, d = st.columns(4)
        s2 = a.date_input("시작일", date(2020, 6, 1), min_value=date(1970, 1, 1), key="s2")
        e2 = b.date_input("종료일", date.today(), min_value=date(1970, 1, 1), key="e2")
        cap = c.number_input("원금 ($)", 1.0, 1e9, 200000.0, step=10000.0)
        lag = d.number_input("배당락→지급 거래일", 0, 10, 3)
        yreb = st.checkbox("인컴 포트폴리오 매년 리밸런싱", False)
        run2 = st.form_submit_button("백테스트 실행", type="primary", width="stretch")

    if run2:
        try:
            iw, gw = parse_weights(inc_text), parse_weights(gro_text)
            if not iw or not gw:
                raise ValueError("인컴/성장 포트폴리오를 모두 입력하세요.")
            if s2 >= e2:
                raise ValueError("시작일이 종료일보다 앞서야 합니다.")
            btk = bench.strip().upper()
            tickers = list(dict.fromkeys(list(iw) + list(gw) + ([btk] if btk else [])))
            with st.spinner("데이터를 불러오는 중..."):
                close, div, notes = load_panel(tickers, s2, e2)
            df, income = sim_income_growth(close, div, iw, gw, cap, int(lag), yreb)
            bres = sim_portfolio(close, div, {btk: 1.0}, cap, 0, None, None, "reinvest") if btk else None
            st.session_state["t2"] = dict(df=df, income=income, bres=bres, btk=btk, notes=notes, cap=cap)
        except Exception as e:
            st.session_state.pop("t2", None)
            st.error(f"오류: {e}")

    if "t2" in st.session_state:
        S = st.session_state["t2"]
        for n in S["notes"]:
            st.info(n)
        df, income, cap = S["df"], S["income"], S["cap"]
        res = pd.DataFrame({"value": df["value"], "invested": cap, "flow": 0.0,
                            "income": income.sum(axis=1)})
        m = compute_metrics(res)
        monthly = income.sum(axis=1).resample("MS").sum()
        monthly = monthly[monthly > 0]
        tot_inc = income.to_numpy().sum()

        st.markdown(f"**기간:** {df.index[0].date()} ~ {df.index[-1].date()}")
        k = st.columns(5)
        k[0].metric("최종 자산", f"${m['최종 자산']:,.0f}", pct(m["최종 자산"] / cap - 1))
        k[1].metric("연평균 수익률", pct(m["연평균 수익률(CAGR)"]))
        k[2].metric("최대 낙폭", pct(m["최대 낙폭(MDD)"]))
        k[3].metric("월평균 분배금", f"${monthly.mean():,.0f}" if len(monthly) else "–")
        k[4].metric("성장 포트폴리오", f"${df['growth_value'].iloc[-1]:,.0f}",
                    f"투입 ${tot_inc:,.0f}", delta_color="off")

        tbl = {"분배금→성장 전략": m}
        if S["bres"] is not None:
            tbl[f"{S['btk']} 일시 투자"] = compute_metrics(S["bres"])
        st.dataframe(fmt_table(tbl).drop(["총 투자금", "돈 가중 수익률(IRR)"]), width="stretch")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.index, y=df["income_value"], name="인컴 포트폴리오",
                                 stackgroup="a", line=dict(color="#6b8fd6", width=0.5)))
        fig.add_trace(go.Scatter(x=df.index, y=df["growth_value"] + df["pending"], name="성장 포트폴리오",
                                 stackgroup="a", line=dict(color="#e08a2c", width=0.5)))
        if S["bres"] is not None:
            fig.add_trace(go.Scatter(x=S["bres"].index, y=S["bres"]["value"], name=f"{S['btk']} 일시 투자",
                                     line=dict(color="#444444", width=1.6)))
        st.plotly_chart(base_layout(fig, "자산 추이 (인컴 + 성장)"), width="stretch")

        fig = go.Figure()
        for i, col in enumerate(income.columns):
            mm = income[col].resample("MS").sum()
            fig.add_trace(go.Bar(x=mm.index, y=mm, name=col, marker_color=COLORS[i % 6]))
        fig.update_layout(barmode="stack")
        st.plotly_chart(base_layout(fig, "월별 받은 분배금", height=330), width="stretch")

        with st.expander("연도별 받은 분배금"):
            y = income.resample("YE").sum()
            y["합계"] = y.sum(axis=1)
            y.index = y.index.year
            st.dataframe(y.map(lambda x: f"${x:,.0f}"), width="stretch")

        st.download_button("일별 데이터 CSV 다운로드",
                           df.join(income.add_prefix("payout_")).to_csv().encode("utf-8-sig"),
                           "income_growth_daily.csv", "text/csv")

# ---------------------------------------------------------------- 탭 3
with tab3:
    st.markdown("""
### 입력 방법
- 한 줄에 하나씩 `티커 비중` 형식으로 입력합니다. 예) `QQQ 60` / `SCHD 40`
- `QQQ:60, SCHD:40`처럼 쉼표로 써도 됩니다. 비중 합계가 100이 아니어도 자동으로 비율을 맞춥니다.
- 티커는 Yahoo Finance 기준입니다. (예: 한국 주식 `005930.KS`, 지수 `^GSPC`)

### 계산 방식
- **배당 재투자**: 배당락일에 해당 종목을 추가 매수합니다.
- **현금으로 보관**: 배당을 현금으로 쌓아 두고 자산에는 포함하지만 재투자하지 않습니다.
- **정기 투자 / 리밸런싱**: 각 주·월·분기·연도의 첫 거래일에 실행합니다.
- **CAGR**: 입금 효과를 뺀 시간가중 수익률. **IRR**: 돈을 넣은 시점을 반영한 실제 연수익률.
- **최대 낙폭**: 고점 대비 가장 크게 떨어졌던 비율(입금 효과 제외).
- 소수점 주식 매수를 가정하며, 세금·수수료·호가 차이는 반영하지 않습니다.

### 주의
- 데이터 시작일은 포트폴리오 안에서 **가장 늦게 상장된 종목**에 맞춰집니다.
- 레버리지 ETF(QLD, TQQQ 등)는 실제 가격을 쓰므로 운용보수·금융비용·변동성 손실이 모두 반영됩니다.
- 데이터는 12시간 동안 캐시됩니다.
""")
