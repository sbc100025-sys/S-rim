"""
데이터·계산 모듈 (화면과 무관한 부분)

- DART: 종목코드, 전 종목 분기/연간 주요계정, 주식수
- 시세: KRX 전종목 시세(FinanceDataReader), 종목별 일봉
- 계산: S-RIM, 모멘텀 지표, 턴어라운드 분류, 보유 종목 매도 신호
"""

from __future__ import annotations

import datetime as dt
import io
import re
import time
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import streamlit as st

DART = "https://opendart.fss.or.kr/api"
REPRT = {1: "11013", 2: "11012", 3: "11014", 4: "11011"}
WORKERS = 6
ROE_CAP = 0.30

# 전략 규칙
MOM_TARGET, MOM_STOP, MOM_TRAIL = 20.0, 10.0, 12.0
TA_STOP = 15.0

ACC = {"영업이익": "op", "당기순이익": "ni", "자산총계": "assets", "부채총계": "liab",
       "자본총계": "equity", "자본금": "capital", "유동자산": "cur_a", "유동부채": "cur_l"}


# ═══ 기간 ═══════════════════════════════════════════════════
def latest_quarter(today: dt.date) -> tuple[int, int]:
    y = today.year
    if today >= dt.date(y, 11, 15):
        return (y, 3)
    if today >= dt.date(y, 8, 15):
        return (y, 2)
    if today >= dt.date(y, 5, 16):
        return (y, 1)
    if today >= dt.date(y, 4, 1):
        return (y - 1, 4)
    return (y - 1, 3)


def prev_q(yq, n=1):
    idx = yq[0] * 4 + (yq[1] - 1) - n
    return (idx // 4, idx % 4 + 1)


def plan_reports(latest):
    quarters = [prev_q(latest, i) for i in range(6)]
    reps = set()
    for y, q in quarters:
        reps |= {(y, 1), (y, 2), (y, 3), (y, 4)} if q == 4 else {(y, q)}
    annual = latest[0] if latest[1] == 4 else latest[0] - 1
    reps |= {(annual, 4), (annual - 3, 4)}
    return quarters, annual, tuple(sorted(reps))


def qlabel(yq):
    return f"{str(yq[0])[2:]}.{yq[1]}Q"


# ═══ DART ═══════════════════════════════════════════════════
def _num(s) -> float:
    s = str(s).replace(",", "").strip()
    if s in ("", "-", "nan", "None"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _get(path, params):
    for _ in range(3):
        try:
            j = requests.get(f"{DART}/{path}", params=params, timeout=30).json()
        except (requests.RequestException, ValueError):
            time.sleep(1)
            continue
        s = j.get("status")
        if s == "000":
            return j.get("list", [])
        if s == "013":
            return []
        if s == "020":
            time.sleep(3)
            continue
        raise RuntimeError(f"DART 오류 {s}: {j.get('message')}")
    return []


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def load_corp_codes(key: str) -> pd.DataFrame:
    r = requests.get(f"{DART}/corpCode.xml", params={"crtfc_key": key}, timeout=60)
    r.raise_for_status()
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
    except zipfile.BadZipFile:
        raise RuntimeError("DART API 키를 확인해 주세요: " + r.text[:200])
    root = ET.fromstring(z.read(z.namelist()[0]))
    rows = []
    for el in root.iter("list"):
        sc = (el.findtext("stock_code") or "").strip()
        if sc:
            rows.append({"stock_code": sc, "corp_code": el.findtext("corp_code").strip(),
                         "name": (el.findtext("corp_name") or "").strip()})
    df = pd.DataFrame(rows)
    return df[~df["name"].str.contains("스팩|SPAC", case=False)].reset_index(drop=True)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_financials(key: str, corp_codes: tuple, reports: tuple) -> pd.DataFrame:
    batches = [corp_codes[i:i + 100] for i in range(0, len(corp_codes), 100)]

    def run(job):
        y, q, b = job
        rows = _get("fnlttMultiAcnt.json", {"crtfc_key": key, "corp_code": ",".join(b),
                                            "bsns_year": str(y), "reprt_code": REPRT[q]})
        for r in rows:
            r["_y"], r["_q"] = y, q
        return rows

    jobs = [(y, q, b) for (y, q) in reports for b in batches]
    with ThreadPoolExecutor(WORKERS) as ex:
        return pd.DataFrame([r for rows in ex.map(run, jobs) for r in rows])


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_shares(key: str, corp_codes: tuple, year: int, q: int) -> dict:
    def run(cc):
        for yy, qq in ((year, q), prev_q((year, q))):
            try:
                rows = _get("stockTotqySttus.json", {"crtfc_key": key, "corp_code": cc,
                                                     "bsns_year": str(yy), "reprt_code": REPRT[qq]})
            except RuntimeError:
                rows = []
            for se in ("보통주", "합계"):
                for r in rows:
                    if r.get("se") == se:
                        n = _num(r.get("istc_totqy")) - np.nan_to_num(_num(r.get("tesstk_co")))
                        if n > 0:
                            return cc, n
        return cc, np.nan

    with ThreadPoolExecutor(WORKERS) as ex:
        return dict(ex.map(run, corp_codes))


# ═══ 시세 ═══════════════════════════════════════════════════
@st.cache_data(ttl=10 * 60, show_spinner=False)
def load_listing() -> pd.DataFrame | None:
    """KRX 전 종목 현재가·시총·주식수. 실패하면 None"""
    try:
        import FinanceDataReader as fdr
        df = fdr.StockListing("KRX")
        df = df.rename(columns={"Code": "stock_code", "Symbol": "stock_code"})
        df["stock_code"] = df["stock_code"].astype(str).str.zfill(6)
        for c in ("Close", "Marcap", "Stocks"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["관리"] = df.get("Dept", pd.Series("", index=df.index)).astype(str).str.contains("관리")
        return df[["stock_code", "Close", "Marcap", "Stocks", "관리"]]
    except Exception:
        return None


def _fetch_one(code: str):
    import FinanceDataReader as fdr
    start = (dt.date.today() - dt.timedelta(days=420)).isoformat()
    try:
        df = fdr.DataReader(code, start)
    except Exception:
        return None
    if df is None or len(df) < 130:
        return None
    return df


@st.cache_data(ttl=60 * 60, show_spinner=False)
def fetch_prices(codes: tuple) -> dict:
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(_fetch_one, codes))
    return {c: r for c, r in zip(codes, res) if r is not None}


# ═══ 재무 가공 ═══════════════════════════════════════════════
def _acc(name):
    name = str(name)
    if "매출" in name:
        return "sales"
    return ACC.get(re.sub(r"\s|\(.*?\)", "", name))


def build_fundamentals(raw: pd.DataFrame, quarters, annual: int) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    raw = raw.copy()
    raw["acc"] = raw["account_nm"].map(_acc)
    raw = raw[raw["acc"].notna()]
    k = ["stock_code", "_y", "_q"]
    cfs = set(map(tuple, raw.loc[raw["fs_div"] == "CFS", k].drop_duplicates().values))
    has = pd.Series([tuple(x) in cfs for x in raw[k].values], index=raw.index)
    raw = raw[(raw["fs_div"] == "CFS") | ~has]
    for c in ("thstrm_amount", "thstrm_add_amount", "frmtrm_amount", "bfefrmtrm_amount"):
        raw[c] = raw[c].map(_num) if c in raw else np.nan
    raw = raw.drop_duplicates(k + ["acc"])

    tabs = {c: raw.pivot_table(index=k, columns="acc", values=c, aggfunc="first").to_dict("index")
            for c in ("thstrm_amount", "thstrm_add_amount", "frmtrm_amount", "bfefrmtrm_amount")}
    th, add = tabs["thstrm_amount"], tabs["thstrm_add_amount"]
    frm, bfe = tabs["frmtrm_amount"], tabs["bfefrmtrm_amount"]
    g = lambda d, code, y, q, a: d.get((code, y, q), {}).get(a, np.nan)

    def flow(code, y, q, a):
        if q < 4:
            return g(th, code, y, q, a)
        ann = g(th, code, y, 4, a)
        parts = [g(th, code, y, i, a) for i in (1, 2, 3)]
        if all(pd.notna(parts)):
            return ann - sum(parts)
        return ann - g(add, code, y, 3, a)

    def better(a, b):
        return pd.notna(a) and pd.notna(b) and a > b + abs(b) * 0.3

    rows = []
    for code in raw["stock_code"].unique():
        eq = g(th, code, *quarters[0], "equity")
        if pd.isna(eq):
            continue
        op = [flow(code, *yq, "op") for yq in quarters]
        sales = [flow(code, *yq, "sales") for yq in quarters]
        ni = [flow(code, *yq, "ni") for yq in quarters[:4]]
        bal = lambda a: g(th, code, *quarters[0], a)

        roes = {}
        for base in (annual, annual - 3):
            for off, d in ((0, th), (1, frm), (2, bfe)):
                n_, e_ = g(d, code, base, 4, "ni"), g(d, code, base, 4, "equity")
                if pd.notna(n_) and pd.notna(e_) and e_ > 0:
                    roes.setdefault(base - off, n_ / e_)
        five = [roes[y] for y in range(annual - 4, annual + 1) if y in roes]
        pos = [min(r, ROE_CAP) for r in five if r > 0]
        roe_norm = float(np.mean(pos)) if len(pos) >= 2 else np.nan
        # 사경인식 3년 가중평균 (최근 3 : 2 : 1)
        w3 = [(roes.get(annual - i), 3 - i) for i in range(3)]
        w3 = [(r, wt) for r, wt in w3 if r is not None]
        roe_w3 = sum(r * wt for r, wt in w3) / sum(wt for _, wt in w3) if w3 else np.nan
        ttm = sum(ni) / eq if all(pd.notna(ni)) and eq > 0 else np.nan

        if pd.notna(op[0]) and op[0] > 0 and op[1] <= 0 and op[2] <= 0:
            kind = "흑자전환"
        elif pd.notna(op[0]) and op[0] > 0 and op[1] > 0 and op[2] <= 0 and op[3] <= 0:
            kind = "흑자 2분기 연속"
        elif pd.notna(op[0]) and op[0] > 0 and op[1] > 0 and better(op[0], op[4]) and better(op[1], op[5]):
            kind = "이익 개선 2분기 연속"
        else:
            kind = None

        liab, cap = bal("liab"), bal("capital")
        cap_prev = g(th, code, *quarters[4], "capital")
        cur_l = bal("cur_l")
        rows.append({
            "stock_code": code, "자본총계": eq,
            "ROE_3년가중": roe_w3, "ROE_TTM": ttm, "정상화ROE": roe_norm,
            "전환유형": kind,
            "매출증가": bool(pd.notna(sales[0]) and pd.notna(sales[4]) and sales[0] > sales[4]),
            "부채비율": liab / eq * 100 if eq > 0 else np.nan,
            "유동비율": bal("cur_a") / cur_l * 100 if pd.notna(cur_l) and cur_l > 0 else np.nan,
            "자본잠식": bool(eq <= 0 or (pd.notna(cap) and eq < cap)),
            "자본금증가율": (cap / cap_prev - 1) * 100 if pd.notna(cap_prev) and cap_prev > 0 else 0.0,
            "op": op, "sales": sales,
        })
    return pd.DataFrame(rows)


# ═══ S-RIM ══════════════════════════════════════════════════
def srim_value(equity, roe, k, w, shares):
    if not all(pd.notna([equity, roe, shares])) or shares <= 0 or equity <= 0:
        return np.nan
    v = (equity + equity * (roe - k) * w / (1 + k - w)) / shares
    return v if v > 0 else np.nan


def srim_table(fund: pd.DataFrame, market: pd.DataFrame, k: float, roe_col: str) -> pd.DataFrame:
    d = fund.merge(market, on="stock_code", how="inner")
    roe = d[roe_col]
    for w, col in ((1.0, "적정가"), (0.9, "적정가_0.9"), (0.8, "적정가_0.8")):
        d[col] = [srim_value(e, r, k, w, s) for e, r, s in zip(d["자본총계"], roe, d["Stocks"])]
    d["ROE(%)"] = roe * 100
    d["현재가"] = d["Close"]
    d["매수가대비(%)"] = d["현재가"] / d["적정가_0.8"] * 100
    d["상승여력(%)"] = (d["적정가"] / d["현재가"] - 1) * 100
    d["PBR"] = d["Marcap"] / d["자본총계"]
    d["시총(억)"] = d["Marcap"] / 1e8

    def sig(r):
        if pd.isna(r["적정가"]) or r["ROE(%)"] <= k * 100:
            return "제외(ROE<k)"
        if r["현재가"] <= r["적정가_0.8"]:
            return "매수 구간"
        if r["현재가"] >= r["적정가"]:
            return "매도 고려"
        return "보유 구간"
    d["구간"] = d.apply(sig, axis=1)
    return d


# ═══ 가격 지표 ═══════════════════════════════════════════════
def momentum_metrics(df: pd.DataFrame) -> dict:
    close, high, vol = df["Close"], df["High"], df["Volume"]
    ma20, ma120 = close.rolling(20).mean(), close.rolling(120).mean()
    last = float(close.iloc[-1])
    high52 = float(high.iloc[-min(250, len(df)):].max())
    prev_high60 = float(high.iloc[-61:-1].max())
    ret = lambda n: (last / float(close.iloc[-n - 1]) - 1) * 100 if len(close) > n else np.nan
    above = bool(last > ma120.iloc[-1])
    slope = bool(ma120.iloc[-1] > ma120.iloc[-21])
    cross = above and bool((close.iloc[-20:] < ma120.iloc[-20:]).any())
    near20 = last >= ma20.iloc[-1] and (last / ma20.iloc[-1] - 1) <= 0.03
    if last > prev_high60:
        stage = "3차: 60일 고점 돌파"
    elif near20 and above:
        stage = "2차: 20일선 눌림 반등"
    elif cross:
        stage = "1차: 120일선 돌파"
    elif above:
        stage = "추세 유지"
    else:
        stage = "-"
    return {"현재가": last, "52주고가대비(%)": last / high52 * 100,
            "6개월수익률(%)": ret(125), "12개월수익률(%)": ret(245),
            "120일선위": above, "120일선우상향": slope, "매수단계": stage,
            "거래대금(억)": float((close * vol).iloc[-20:].mean() / 1e8)}


def turnaround_metrics(df: pd.DataFrame) -> dict:
    close, low, vol = df["Close"], df["Low"], df["Volume"]
    ma120 = close.rolling(120).mean()
    last = float(close.iloc[-1])
    low52 = float(low.iloc[-min(250, len(df)):].min())
    return {"현재가": last, "52주저점대비(%)": (last / low52 - 1) * 100,
            "120일선위": bool(last > ma120.iloc[-1]),
            "120일선하락멈춤": bool(ma120.iloc[-1] >= ma120.iloc[-21] * 0.995),
            "거래량비율": float(vol.iloc[-20:].mean() / max(vol.iloc[-60:].mean(), 1))}


# ═══ 보유 종목 신호 ══════════════════════════════════════════
def signal_srim(price, avg, row, k):
    s = []
    if pd.isna(row.get("ROE(%)", np.nan)) or row["ROE(%)"] <= k * 100:
        return ["ROE가 k 아래 → 정리 검토"], np.nan
    if pd.notna(row.get("적정가")) and price >= row["적정가"]:
        s.append("적정가 도달 → 일부 매도")
    if pd.notna(row.get("적정가_0.8")) and price <= row["적정가_0.8"]:
        s.append("매수 구간 → 추가매수 가능")
    return s, row.get("적정가")


def signal_momentum(price_df, avg, buy_date):
    close = price_df["Close"]
    last = float(close.iloc[-1])
    ma60 = float(close.rolling(60).mean().iloc[-1])
    ma120 = float(close.rolling(120).mean().iloc[-1])
    since = close[close.index >= pd.Timestamp(buy_date)] if buy_date else close
    peak = float(since.max()) if len(since) else last
    pnl = (last / avg - 1) * 100
    s = []
    if pnl >= MOM_TARGET:
        s.append(f"+{MOM_TARGET:.0f}% → 절반 익절")
        if last <= peak * (1 - MOM_TRAIL / 100):
            s.append(f"고점 -{MOM_TRAIL:.0f}% → 잔량 매도")
    if pnl <= -MOM_STOP:
        s.append(f"-{MOM_STOP:.0f}% 손절")
    if last < ma120:
        s.append("120일선 이탈")
    elif pnl > 0 and last < ma60:
        s.append("60일선 이탈 → 잔량 매도 검토")
    if buy_date and (dt.date.today() - buy_date).days >= 90 and abs(pnl) < 5:
        s.append("3개월 정체 → 교체 검토")
    return s, avg * (1 + MOM_TARGET / 100)


def signal_turnaround(price, avg, fund_row, fair, buy_date):
    op = fund_row["op"]
    s = []
    if pd.notna(op[0]) and op[0] <= 0:
        s.append("최근 분기 적자 → 전환 실패, 매도")
    elif pd.notna(op[1]) and pd.notna(op[4]) and op[0] < op[1] * 0.5 and op[0] < op[4]:
        s.append("영업이익 급감 → 매도 검토")
    if price <= avg * (1 - TA_STOP / 100):
        s.append(f"-{TA_STOP:.0f}% 손절")
    if pd.notna(fair) and price >= fair:
        s.append("정상화 적정가 도달 → 익절 검토")
    if buy_date and (dt.date.today() - buy_date).days >= 365 and not (pd.notna(fair) and price >= fair):
        s.append("1년 경과 → 재검토")
    return s, fair
