import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
try:
    import FinanceDataReader as fdr
except ImportError:
    fdr = None

from scipy.signal import argrelextrema
from sklearn.cluster import KMeans

import plotly.graph_objects as go

st.set_page_config(page_title="지지/저항 + 비교 + 경고 + 예측", layout="wide")

# -----------------------
# 데이터 로딩
# -----------------------
@st.cache_data(ttl=60*30)
def get_krx_listing():
    df = fdr.StockListing("KRX")[["Code", "Name", "Market"]].dropna()
    df["label"] = df["Name"] + " (" + df["Code"] + ")"
    return df

def get_us_data(ticker: str, period: str):
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)

    # ✅ MultiIndex 컬럼이면 1단(OHLCV)만 남기기: ("Close","NVDA") -> "Close"
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna().copy()

    # ✅ Date를 index로 고정 (차트/예측에서 날짜축 정상화)
    df = df.reset_index()
    if "Date" not in df.columns:
        df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.set_index("Date")

    # ✅ Close 숫자형 보장
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Close"])
    return df

# -----------------------
# 지지/저항 레벨 찾기
# -----------------------
def _cluster_levels(values: np.ndarray, n_levels: int):
    if len(values) == 0:
        return []
    values = np.array(values, dtype=float)

    # 값이 적으면 그대로
    if len(values) <= n_levels:
        return sorted(list({round(float(v), 2) for v in values}))

    X = values.reshape(-1, 1)
    k = min(n_levels, len(values))
    km = KMeans(n_clusters=k, random_state=42, n_init="auto").fit(X)
    centers = sorted([float(c[0]) for c in km.cluster_centers_])
    return [round(x, 2) for x in centers]

def find_support_resistance(close: pd.Series, order: int = 7, n_levels: int = 5):
    arr = close.values.astype(float)

    lows_idx = argrelextrema(arr, np.less_equal, order=order)[0]
    highs_idx = argrelextrema(arr, np.greater_equal, order=order)[0]

    lows = arr[lows_idx] if len(lows_idx) else np.array([])
    highs = arr[highs_idx] if len(highs_idx) else np.array([])

    supports = _cluster_levels(lows, n_levels)
    resistances = _cluster_levels(highs, n_levels)

    return supports, resistances

# -----------------------
# 경고(급락) 판단
# -----------------------
def compute_alerts(close: pd.Series):
    last = float(close.iloc[-1])
    # 최근 5거래일 수익률
    if len(close) >= 6:
        r5 = (last / float(close.iloc[-6]) - 1.0) * 100
    else:
        r5 = 0.0

    peak = float(close.max())
    mdd = (last / peak - 1.0) * 100  # 음수

    alerts = []
    if r5 <= -8:
        alerts.append(f"최근 5거래일 기준 급락 경고: {r5:.1f}%")
    if mdd <= -15:
        alerts.append(f"고점 대비 낙폭(MDD) 경고: {mdd:.1f}%")
    return alerts, r5, mdd

# -----------------------
# 간단 예측선(회귀 기반)
# -----------------------
def simple_forecast(close: pd.Series, lookback: int = 120, horizon: int = 20):
    if len(close) < 30:
        return None

    y = np.log(close.tail(lookback).values.astype(float))
    x = np.arange(len(y)).astype(float)

    # 선형회귀 (numpy polyfit)
    a, b = np.polyfit(x, y, 1)  # y = a*x + b
    y_hat = a*x + b
    resid = y - y_hat
    sigma = float(np.std(resid))

    # 미래
    x_future = np.arange(len(y), len(y) + horizon).astype(float)
    y_future = a*x_future + b

    # exp로 가격 복원
    pred = np.exp(y_future)
    upper = np.exp(y_future + 1.0*sigma)
    lower = np.exp(y_future - 1.0*sigma)

    return pred, upper, lower

# -----------------------
# 차트
# -----------------------
def make_chart(df: pd.DataFrame, supports, resistances, title, buy_band_pct: float, show_forecast: bool):

    close = df["Close"].astype(float)
    last = float(close.iloc[-1])

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=close,
            mode="lines",
            name="Close"
        )
    )

    # 지지선
    for s in supports:
        fig.add_hline(y=float(s), line_dash="dash", opacity=0.8)

    # 저항선
    for r in resistances:
        fig.add_hline(y=float(r), line_dash="dot", opacity=0.8)

    # 매수존
    if supports:
        nearest_s = min(supports, key=lambda x: abs(last - float(x)))
        s = float(nearest_s)
        band_top = s * (1 + buy_band_pct / 100.0)
        fig.add_hrect(
            y0=s,
            y1=band_top,
            fillcolor="green",
            opacity=0.15,
            line_width=0
        )

    # 예측선
    if show_forecast:
        fc = simple_forecast(close, lookback=120, horizon=20)
        if fc is not None:
            pred, upper, lower = fc
            future_idx = pd.bdate_range(df.index[-1], periods=21)[1:]

            fig.add_trace(go.Scatter(x=future_idx, y=pred, mode="lines", name="Forecast"))
            fig.add_trace(go.Scatter(x=future_idx, y=upper, mode="lines", name="Upper", opacity=0.4))
            fig.add_trace(go.Scatter(x=future_idx, y=lower, mode="lines", name="Lower", opacity=0.4))

    fig.update_layout(
        title=f"{title} | Last: {last:.2f}",
        xaxis_title="Date",
        yaxis_title="Price",
        height=650
    )

    return fig

def normalized_compare_chart(series_dict: dict):
    fig = go.Figure()
    for name, s in series_dict.items():
        s = s.dropna().astype(float)
        base = float(s.iloc[0])
        norm = (s / base) * 100.0
        fig.add_trace(go.Scatter(x=norm.index, y=norm, mode="lines", name=name))
    fig.update_layout(
        title="여러 종목 비교 (정규화: 시작=100)",
        xaxis_title="Date", yaxis_title="Index",
        height=500
    )
    return fig

# -----------------------
# UI
# -----------------------
st.title("📈 지지/저항 자동표시 웹앱 (Pro MVP)")

colA, colB, colC, colD = st.columns([1, 2, 1, 1])
with colA:
    market = st.selectbox("시장", ["미국", "한국"])
    if market == "한국" and fdr is None:
        st.error("한국(KRX) 기능은 현재 비활성입니다.")
        st.stop()
with colB:
    if market == "한국":
        listing = get_krx_listing()
        picked = st.selectbox("회사명 검색", listing["label"].tolist())
        code = picked.split("(")[-1].replace(")", "").strip()
        ticker_text_default = code
        st.caption(f"선택 코드: {code}")
    else:
        ticker_text_default = "NVDA"
    tickers_text = st.text_input("티커/종목 (여러 개면 콤마 , )", value=ticker_text_default)
with colC:
    period = st.selectbox("기간", ["6mo", "1y", "2y", "5y"], index=2)
with colD:
    n_levels = st.slider("레벨 개수(지지/저항)", 3, 10, 5)

colE, colF, colG = st.columns([1, 1, 1])
with colE:
    order = st.slider("민감도(스윙 탐지)", 3, 25, 7)
with colF:
    buy_band = st.slider("매수존 폭(%)", 0.5, 10.0, 2.0, 0.5)
with colG:
    show_forecast = st.toggle("예측선 표시(가이드)", value=True)

run = st.button("분석 실행")

if run:

    tickers = [t.strip() for t in tickers_text.split(",") if t.strip()]

    if not tickers:
        st.error("티커를 입력하세요")
        st.stop()

    compare_series = {}
    summary_rows = []

for t in tickers:

    try:
        if market == "미국":
            df = get_us_data(t.upper(), period)
            title = f"US: {t.upper()}"
        else:
            code = t
            years = 2 if period in ["6mo", "1y", "2y"] else 5
            df = get_kr_data(code, years=years)
            title = f"KR: {code}"

        if df.empty or "Close" not in df.columns:
            summary_rows.append([title, "데이터 없음", "", "", ""])
            continue

        close = df["Close"].astype(float)

        supports, resistances = find_support_resistance(
            close,
            order=order,
            n_levels=n_levels
        )

        alerts, r5, mdd = compute_alerts(close)

        last = float(close.iloc[-1])

        summary_rows.append([
            title,
            f"{last:.2f}",
            ", ".join(map(str, supports)),
            ", ".join(map(str, resistances)),
            " / ".join(alerts) if alerts else "정상"
        ])

        compare_series[title] = close

        # 단일 종목이면 차트 출력
        if len(tickers) == 1:
            fig = make_chart(
                df,
                supports,
                resistances,
                title,
                buy_band_pct=buy_band,
                show_forecast=show_forecast
            )
            st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"{t} 처리 중 오류: {e}")


    st.subheader("요약")
    st.dataframe(pd.DataFrame(summary_rows, columns=["종목", "마지막가", "지지선", "저항선", "경고"]))

    if len(compare_series) >= 2:
        st.subheader("여러 종목 비교")
        st.plotly_chart(normalized_compare_chart(compare_series), use_container_width=True)


st.caption("주의: 본 앱은 교육/연구용 분석 도구이며 투자 조언이 아닙니다.")

