"""화면 구성 — 두 기기가 같은 코드를 쓰고, Profile 에 따라 배치만 달라집니다."""

from __future__ import annotations

import datetime as dt
import os

import numpy as np
import pandas as pd
import streamlit as st

import core
import ui
from ui import Profile, fmt, pct_span

NUM = lambda f="%,.0f": st.column_config.NumberColumn(format=f)


# ═══ 데이터 준비 ══════════════════════════════════════════════
def _resolve_key():
    try:
        if "DART_API_KEY" in st.secrets:
            return st.secrets["DART_API_KEY"]
    except Exception:
        pass
    return os.environ.get("DART_API_KEY") or st.session_state.get("dart_key_input")


def _market_fallback(key, fund, corp, quarters):
    """KRX 전종목 시세를 못 받을 때: ROE가 낮지 않은 종목만 DART 주식수 + 일봉 종가로 대체"""
    cand = fund[(fund["ROE_3년가중"] > 0.03) | fund["전환유형"].notna()].merge(corp, on="stock_code")
    shares = core.load_shares(key, tuple(cand["corp_code"]), *quarters[0])
    prices = core.fetch_prices(tuple(cand["stock_code"]))
    rows = []
    for _, r in cand.iterrows():
        p, s = prices.get(r["stock_code"]), shares.get(r["corp_code"], np.nan)
        if p is None or pd.isna(s):
            continue
        c = float(p["Close"].iloc[-1])
        rows.append({"stock_code": r["stock_code"], "Close": c, "Stocks": s, "Marcap": c * s, "관리": False})
    return pd.DataFrame(rows)


def load_data(key):
    latest = core.latest_quarter(dt.date.today())
    quarters, annual, reports = core.plan_reports(latest)
    corp = core.load_corp_codes(key)
    raw = core.load_financials(key, tuple(corp["corp_code"]), reports)
    fund = core.build_fundamentals(raw, quarters, annual).merge(corp, on="stock_code", how="left")
    market = core.load_listing()
    source = "KRX 전종목 시세"
    if market is None or market.empty:
        market = _market_fallback(key, fund, corp, quarters)
        source = "DART 주식수 + 일봉 종가 (KRX 시세 연결 실패)"
    return {"fund": fund, "market": market, "quarters": quarters, "annual": annual,
            "source": source, "corp": corp}


# ═══ S-RIM ═══════════════════════════════════════════════════
def page_srim(p: Profile, data, k, roe_col):
    srim = core.srim_table(data["fund"], data["market"], k, roe_col)
    srim = srim.rename(columns={"name": "종목명", "stock_code": "종목코드", "부채비율": "부채비율(%)"})

    q = st.text_input("종목 검색", placeholder="종목명 또는 코드", key="srim_q")
    flt, res = ui.split(p)
    with flt:
        zones = st.multiselect("구간", ["매수 구간", "보유 구간", "매도 고려"], default=["매수 구간"])
        min_cap = st.number_input("시가총액 최소 (억)", 0, 100000, 500, 100)
        max_debt = st.slider("부채비율 최대 (%)", 50, 500, 300, 10, key="s_debt")
        no_admin = st.checkbox("관리종목 제외", True)
        st.caption("매수 구간: 현재가 ≤ w=0.8 가격 · 매도 고려: 현재가 ≥ w=1 가격")

    f = srim
    if q:
        f = f[f["종목명"].str.contains(q, case=False, na=False) | f["종목코드"].str.contains(q)]
    else:
        f = f[f["구간"].isin(zones) & (f["시총(억)"] >= min_cap) & (f["부채비율(%)"] <= max_debt)]
        if no_admin:
            f = f[~f["관리"]]
    f = f.sort_values("매수가대비(%)")

    cols = ["종목명", "종목코드", "구간", "현재가", "적정가_0.8", "적정가_0.9", "적정가", "매수가대비(%)",
            "상승여력(%)", "ROE(%)", "PBR", "시총(억)", "부채비율(%)"]
    compact = ["종목명", "구간", "현재가", "적정가_0.8", "상승여력(%)"]
    cfg = {c: NUM() for c in ("현재가", "적정가_0.8", "적정가_0.9", "적정가", "시총(억)")}
    cfg.update({c: NUM("%.1f") for c in ("매수가대비(%)", "상승여력(%)", "ROE(%)", "부채비율(%)")})
    cfg["PBR"] = NUM("%.2f")

    def card(r):
        tone = "buy" if r["구간"] == "매수 구간" else "sell" if r["구간"] == "매도 고려" else ""
        ui.card(r["종목명"], r["종목코드"], r["구간"],
                f"현재 <b>{fmt(r['현재가'])}</b> · 매수가 {fmt(r['적정가_0.8'])} · 적정가 {fmt(r['적정가'])}"
                f"<br>적정가까지 {pct_span(r['상승여력(%)'])}",
                f"ROE {fmt(r['ROE(%)'], 1)}% · PBR {fmt(r['PBR'], 2)} · 시총 {fmt(r['시총(억)'])}억", tone)

    with res:
        st.markdown(f"**{len(f)}종목**" + ("" if q else f" · 전체 {len(srim)}종목 중"))
        ui.results(p, f, cols, compact, card, cfg, "srim.csv")
    return srim


# ═══ 모멘텀 ══════════════════════════════════════════════════
def page_momentum(p: Profile, srim: pd.DataFrame, k):
    st.caption("S-RIM 기준가 이하 + 52주 신고가 근처 + 120일선 위. 보유 2~12개월, 목표 +20%.")
    flt, res = ui.split(p)
    with flt:
        base_col = st.selectbox("S-RIM 기준가", ["적정가_0.8", "적정가_0.9", "적정가"], index=2,
                                help="모멘텀 종목은 이미 올라 있어 w=1 기준을 권장")
        tol = st.slider("기준가 대비 최대 (%)", 70, 130, 100, key="m_tol")
        near = st.slider("52주 고가 대비 최소 (%)", 60, 100, 85)
        min_val = st.slider("20일 평균 거래대금 최소 (억)", 0, 200, 10)
        trend = st.checkbox("120일선 위 + 우상향", True)
        stage_only = st.checkbox("매수 신호 종목만", False)

    with res:
        if not st.session_state.get("mom_on"):
            if st.button("모멘텀 후보 찾기", type="primary", key="mom_btn"):
                st.session_state["mom_on"] = True
                st.rerun()
            st.caption("일봉 데이터를 받아야 해서 처음엔 30초~1분 걸려요")
            return
        base = srim[(srim["구간"] != "제외(ROE<k)") & (srim["현재가"] <= srim[base_col] * tol / 100)]
        base = base.nsmallest(400, "매수가대비(%)")
        with st.spinner(f"{len(base)}종목 주가 분석 중…"):
            prices = core.fetch_prices(tuple(base["종목코드"]))
        rows = []
        for _, r in base.iterrows():
            px = prices.get(r["종목코드"])
            if px is None:
                continue
            m = core.momentum_metrics(px)
            rows.append({"종목명": r["종목명"], "종목코드": r["종목코드"], **m,
                         "기준가대비(%)": m["현재가"] / r[base_col] * 100, "ROE(%)": r["ROE(%)"]})
        t = pd.DataFrame(rows)
        if not t.empty:
            t = t[(t["52주고가대비(%)"] >= near) & (t["거래대금(억)"] >= min_val)]
            if trend:
                t = t[t["120일선위"] & t["120일선우상향"]]
            if stage_only:
                t = t[t["매수단계"].str.match(r"^[123]차")]
        if not t.empty:
            rk = lambda s, a=True: s.rank(pct=True, ascending=a) * 100
            t["점수"] = (rk(t["6개월수익률(%)"]) * .4 + rk(t["52주고가대비(%)"]) * .3
                       + rk(t["기준가대비(%)"], False) * .3).round(0)
            t = t.sort_values("점수", ascending=False)

        cols = ["종목명", "종목코드", "점수", "매수단계", "현재가", "기준가대비(%)", "52주고가대비(%)",
                "6개월수익률(%)", "12개월수익률(%)", "거래대금(억)", "ROE(%)"]
        compact = ["종목명", "점수", "매수단계", "현재가", "6개월수익률(%)"]
        cfg = {"점수": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
               "현재가": NUM(), "거래대금(억)": NUM()}
        cfg.update({c: NUM("%.1f") for c in cols[5:] if c not in cfg})

        def card(r):
            ui.card(r["종목명"], r["종목코드"], r["매수단계"],
                    f"현재 <b>{fmt(r['현재가'])}</b> · 6개월 {pct_span(r['6개월수익률(%)'])}"
                    f" · 점수 <b>{fmt(r['점수'])}</b>",
                    f"52주고가 {fmt(r['52주고가대비(%)'])}% · 기준가 {fmt(r['기준가대비(%)'])}%"
                    f" · 거래대금 {fmt(r['거래대금(억)'])}억",
                    "buy" if str(r["매수단계"])[:1] in "123" else "")

        st.markdown(f"**후보 {len(t)}종목** / 분석 {len(prices)}종목")
        ui.results(p, t if not t.empty else pd.DataFrame(columns=cols), cols, compact, card, cfg,
                   "momentum.csv")
        with st.expander("매수·매도 규칙"):
            st.markdown(
                "- **1차 40%** 120일선 돌파 · **2차 30%** 20일선 눌림 반등 · **3차 30%** 60일 고점 돌파\n"
                "- 물타기 금지 (물타기는 S-RIM 계좌에서만)\n"
                "- **+20%** 절반 익절 → 잔량은 고점 -12% 또는 60일선 이탈 시 매도\n"
                "- **손절** 평단 -10% 또는 120일선 이탈 · 3개월 정체 시 교체")


# ═══ 턴어라운드 ═══════════════════════════════════════════════
def page_turnaround(p: Profile, data, srim: pd.DataFrame, k, w):
    quarters = data["quarters"]
    st.caption(f"실적 전환 + 생존성 + 정상화 S-RIM 이하 + 바닥 탈출 · 기준 {core.qlabel(quarters[0])} "
               f"(전년 {core.qlabel(quarters[4])}) · 보유 6개월~1년")
    flt, res = ui.split(p)
    with flt:
        kinds = st.multiselect("실적 전환 유형", ["흑자전환", "흑자 2분기 연속", "이익 개선 2분기 연속"],
                               default=["흑자전환", "흑자 2분기 연속", "이익 개선 2분기 연속"])
        need_sales = st.checkbox("매출도 전년 동기 대비 증가", True)
        max_debt = st.slider("부채비율 최대 (%)", 50, 400, 200, 10, key="t_debt")
        min_cur = st.slider("유동비율 최소 (%)", 50, 200, 100, 10)
        max_cap = st.slider("자본금 1년 증가율 최대 (%)", 0, 50, 10, help="유상증자·CB 전환 거르기")
        max_val = st.slider("정상화 적정가 대비 최대 (%)", 50, 130, 100)
        low_rng = st.slider("52주 저점 대비 (%)", 0, 150, (15, 50))
        need_ma = st.checkbox("120일선 위 또는 하락 멈춤", True)
        need_vol = st.checkbox("거래량 증가 (20일 > 60일)", True)

    with res:
        fd = data["fund"].merge(data["market"], on="stock_code", how="inner")
        f = fd[fd["전환유형"].isin(kinds) & (fd["부채비율"] <= max_debt) & (fd["유동비율"] >= min_cur)
               & ~fd["자본잠식"] & (fd["자본금증가율"] <= max_cap) & fd["정상화ROE"].notna() & ~fd["관리"]]
        if need_sales:
            f = f[f["매출증가"]]
        f = f.copy()
        f["정상화적정가"] = [core.srim_value(e, r, k, w, s)
                         for e, r, s in zip(f["자본총계"], f["정상화ROE"], f["Stocks"])]
        f = f[f["Close"] <= f["정상화적정가"] * max_val / 100]
        st.markdown(f"실적·재무·밸류 통과 **{len(f)}종목**")

        if not st.session_state.get("ta_on"):
            if st.button("주가 조건까지 확인", type="primary", key="ta_btn"):
                st.session_state["ta_on"] = True
                st.rerun()
            return
        with st.spinner("주가 분석 중…"):
            prices = core.fetch_prices(tuple(f["stock_code"]))
        rows = []
        for _, r in f.iterrows():
            px = prices.get(r["stock_code"])
            if px is None:
                continue
            m = core.turnaround_metrics(px)
            fair = r["정상화적정가"]
            rows.append({
                "종목명": r["name"], "종목코드": r["stock_code"], "매수단계": r["전환유형"], **m,
                "정상화적정가": fair, "상승여력(%)": (fair / m["현재가"] - 1) * 100,
                "PBR": r["Marcap"] / r["자본총계"], "정상화ROE(%)": r["정상화ROE"] * 100,
                "현재ROE(%)": r["ROE_TTM"] * 100,
                "영업이익(억)": r["op"][0] / 1e8, "전년동기(억)": r["op"][4] / 1e8,
                "부채비율(%)": r["부채비율"], "유동비율(%)": r["유동비율"],
                "_op": r["op"], "_sales": r["sales"],
                "_impr": (r["op"][0] - r["op"][4]) / r["Marcap"] if pd.notna(r["op"][4]) else np.nan,
            })
        t = pd.DataFrame(rows)
        if not t.empty:
            t = t[t["52주저점대비(%)"].between(*low_rng)]
            if need_ma:
                t = t[t["120일선위"] | t["120일선하락멈춤"]]
            if need_vol:
                t = t[t["거래량비율"] > 1]
        if not t.empty:
            rk = lambda s, a=True: s.rank(pct=True, ascending=a).fillna(0) * 100
            t["점수"] = (rk(t["상승여력(%)"]) * .4 + rk(t["_impr"]) * .3 + rk(t["PBR"], False) * .15
                       + rk(t["거래량비율"]) * .15).round(0)
            t = t.sort_values("점수", ascending=False).reset_index(drop=True)

        cols = ["종목명", "종목코드", "점수", "매수단계", "현재가", "정상화적정가", "상승여력(%)", "PBR",
                "정상화ROE(%)", "현재ROE(%)", "영업이익(억)", "전년동기(억)", "부채비율(%)", "유동비율(%)",
                "52주저점대비(%)"]
        compact = ["종목명", "점수", "매수단계", "현재가", "상승여력(%)"]
        cfg = {"점수": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
               "현재가": NUM(), "정상화적정가": NUM(), "PBR": NUM("%.2f")}
        cfg.update({c: NUM("%.1f") for c in cols[6:] if c not in cfg})

        def card(r):
            ui.card(r["종목명"], r["종목코드"], r["매수단계"],
                    f"현재 <b>{fmt(r['현재가'])}</b> · 정상화 적정가 {fmt(r['정상화적정가'])} "
                    f"({pct_span(r['상승여력(%)'])})",
                    f"영업이익 {fmt(r['전년동기(억)'])}억 → <b>{fmt(r['영업이익(억)'])}억</b> · "
                    f"PBR {fmt(r['PBR'], 2)} · 부채 {fmt(r['부채비율(%)'])}%", "buy")

        st.markdown(f"**최종 후보 {len(t)}종목**")
        ui.results(p, t if not t.empty else pd.DataFrame(columns=cols), cols, compact, card, cfg,
                   "turnaround.csv")

        if not t.empty:
            labels = t["종목명"] + " (" + t["종목코드"] + ")"
            pick = st.selectbox("분기 실적 추이", labels, key="ta_pick")
            r = t.iloc[int(np.flatnonzero(labels == pick)[0])]
            qs = [core.qlabel(x) for x in reversed(quarters)]
            st.bar_chart(pd.DataFrame({"영업이익(억)": [v / 1e8 for v in reversed(r["_op"])]},
                                      index=pd.Index(qs, name="분기")), height=p.chart_height)
            st.caption("매출(억): " + " → ".join(fmt(v / 1e8) for v in reversed(r["_sales"])))

        with st.expander("매수·매도 규칙"):
            st.markdown(
                "- **1차** 흑자전환 확인 · **2차** 다음 분기도 흑자\n"
                "- **목표** 정상화 S-RIM 적정가 · 보유 6개월~1년\n"
                "- **손절** 다음 분기 실적 재악화(가격 무관) 또는 평단 -15%\n"
                "- 감사의견·이자보상배율은 자동 확인이 안 되니 매수 전 DART 공시에서 확인")


# ═══ 포트폴리오 ═══════════════════════════════════════════════
STRAT = {"s": "S-RIM", "s-rim": "S-RIM", "srim": "S-RIM", "에스림": "S-RIM",
         "m": "모멘텀", "모멘텀": "모멘텀", "t": "턴어라운드", "턴": "턴어라운드", "턴어라운드": "턴어라운드"}
TRANCHE = {"S-RIM": "3회 균등 (33/33/34)", "모멘텀": "40 / 30 / 30 (오를 때 추가)",
           "턴어라운드": "50 / 50 (흑전 확인 → 다음 분기 확인)"}


def _parse_holdings(text):
    out = []
    for line in text.strip().splitlines():
        parts = [x.strip() for x in line.replace("\t", ",").split(",") if x.strip()]
        if len(parts) < 4:
            continue
        s = STRAT.get(parts[0].lower())
        try:
            out.append({"전략": s, "종목코드": parts[1].zfill(6), "평단": float(parts[2]),
                        "수량": float(parts[3]),
                        "매수일": dt.date.fromisoformat(parts[4]) if len(parts) > 4 else None})
        except ValueError:
            continue
    return [h for h in out if h["전략"]]


def page_portfolio(p: Profile, data, srim: pd.DataFrame, k, w):
    st.markdown("#### 자금 배분")
    box = st.expander("배분 설정 (총액·비중·종목수)", expanded=False) if p.cards else st.container()
    with box:
        total = st.number_input("총 투자금 (만원)", 0, 10_000_000, 5000, 100)
        wcol = st.columns(3)
        ws = wcol[0].number_input("S-RIM %", 0, 100, 80, 5)
        wm = wcol[1].number_input("모멘텀 %", 0, 100, 10, 5)
        wt = wcol[2].number_input("턴어라운드 %", 0, 100, 10, 5)
        ncol = st.columns(3)
        ns = ncol[0].number_input("S-RIM 종목수", 1, 30, 12)
        nm = ncol[1].number_input("모멘텀 종목수", 1, 10, 4)
        nt = ncol[2].number_input("턴어라운드 종목수", 1, 10, 3)
    if ws + wm + wt != 100:
        st.warning(f"비중 합계가 {ws + wm + wt}%예요. 100%로 맞춰주세요.")
    target = {"S-RIM": ws, "모멘텀": wm, "턴어라운드": wt}
    plan = pd.DataFrame([
        {"전략": s, "비중(%)": target[s], "금액(만원)": total * target[s] / 100, "종목수": n,
         "종목당(만원)": total * target[s] / 100 / n, "분할매수": TRANCHE[s]}
        for s, n in (("S-RIM", ns), ("모멘텀", nm), ("턴어라운드", nt))])
    st.dataframe(plan, hide_index=True, width="stretch",
                 column_config={"금액(만원)": NUM(), "종목당(만원)": NUM()})

    st.divider()
    st.markdown("#### 보유 종목 점검")
    up = st.file_uploader("저장해 둔 보유목록 불러오기 (.txt)", type=["txt", "csv"])
    if up is not None:
        st.session_state["holdings"] = up.read().decode("utf-8-sig")
    text = st.text_area("한 줄에 하나: 전략(S/M/T), 종목코드, 평단, 수량, 매수일(선택)",
                        value=st.session_state.get("holdings", ""), height=140,
                        placeholder="S, 005930, 71500, 30, 2026-06-01\nM, 000660, 180000, 5, 2026-10-02\n"
                                    "T, 035420, 190000, 3")
    st.session_state["holdings"] = text
    if text:
        st.download_button("보유목록 저장", text.encode("utf-8"), "holdings.txt", "text/plain")
    hold = _parse_holdings(text) if text else []
    if not hold:
        st.caption("모바일에서는 '보유목록 저장'으로 파일 앱에 저장해 두고 다음에 불러오세요.")
        return

    codes = tuple({h["종목코드"] for h in hold})
    prices = core.fetch_prices(codes)
    s_idx = srim.set_index("종목코드")
    f_idx = data["fund"].merge(data["market"], on="stock_code").set_index("stock_code")
    rows = []
    for h in hold:
        c_ = h["종목코드"]
        px = prices.get(c_)
        if px is None:
            continue
        price = float(px["Close"].iloc[-1])
        name = s_idx.loc[c_, "종목명"] if c_ in s_idx.index else c_
        if h["전략"] == "S-RIM":
            sig, tgt = core.signal_srim(price, h["평단"], s_idx.loc[c_] if c_ in s_idx.index else {}, k)
        elif h["전략"] == "모멘텀":
            sig, tgt = core.signal_momentum(px, h["평단"], h["매수일"])
        else:
            if c_ in f_idx.index:
                r = f_idx.loc[c_]
                fair = core.srim_value(r["자본총계"], r["정상화ROE"], k, w, r["Stocks"])
                sig, tgt = core.signal_turnaround(price, h["평단"], r, fair, h["매수일"])
            else:
                sig, tgt = ["재무 데이터 없음"], np.nan
        stop = {"S-RIM": np.nan, "모멘텀": h["평단"] * (1 - core.MOM_STOP / 100),
                "턴어라운드": h["평단"] * (1 - core.TA_STOP / 100)}[h["전략"]]
        rows.append({"전략": h["전략"], "종목명": name, "종목코드": c_, "평단": h["평단"], "현재가": price,
                     "수량": h["수량"], "평가액(만원)": price * h["수량"] / 1e4,
                     "수익률(%)": (price / h["평단"] - 1) * 100, "목표가": tgt, "손절가": stop,
                     "신호": " / ".join(sig) if sig else "보유"})
    t = pd.DataFrame(rows)
    if t.empty:
        st.warning("주가를 불러온 종목이 없어요.")
        return

    val = t["평가액(만원)"].sum()
    cost = (t["평단"] * t["수량"]).sum() / 1e4
    mc = st.columns(3)
    mc[0].metric("평가액", f"{val:,.0f}만원")
    mc[1].metric("손익", f"{val - cost:+,.0f}만원", f"{(val / cost - 1) * 100:+.1f}%")
    mc[2].metric("종목수", f"{len(t)}")

    by = t.groupby("전략")["평가액(만원)"].sum()
    wt_df = pd.DataFrame({"목표(%)": pd.Series(target), "현재(%)": by / val * 100}).fillna(0)
    st.bar_chart(wt_df, height=p.chart_height, stack=False)
    for s, r in wt_df.iterrows():
        gap = r["현재(%)"] - r["목표(%)"]
        if abs(gap) >= 5:
            st.info(f"{s}: 목표보다 {gap:+.0f}%p → "
                    f"{'수익 일부를 다른 전략으로 이동' if gap > 0 else '신규 매수로 비중 채우기'}")

    cols = ["전략", "종목명", "현재가", "평단", "수익률(%)", "평가액(만원)", "목표가", "손절가", "신호"]
    cfg = {c: NUM() for c in ("현재가", "평단", "평가액(만원)", "목표가", "손절가")}
    cfg["수익률(%)"] = NUM("%.1f")

    def card(r):
        alert = r["신호"] != "보유"
        ui.card(r["종목명"], r["전략"], r["신호"] if alert else "보유",
                f"현재 <b>{fmt(r['현재가'])}</b> · 평단 {fmt(r['평단'])} · {pct_span(r['수익률(%)'])}",
                f"목표 {fmt(r['목표가'])} · 손절 {fmt(r['손절가'])} · 평가 {fmt(r['평가액(만원)'])}만원",
                "sell" if alert else "")

    ui.results(p, t, cols, ["전략", "종목명", "수익률(%)", "신호"], card, cfg, "holdings_check.csv")


# ═══ 도움말 ══════════════════════════════════════════════════
def page_help(p: Profile, data):
    home = ("**아이폰 홈 화면에 추가**: Safari로 앱 주소 열기 → 아래 공유 버튼 → '홈 화면에 추가'. "
            "앱처럼 전체 화면으로 열려요.") if p.cards else (
        "**탭 S8 홈 화면에 추가**: 크롬(또는 삼성 인터넷)으로 열기 → 메뉴 ⋮ → '홈 화면에 추가'. "
        "가로 모드에서 필터가 왼쪽에 고정되고, 세로 모드나 분할 화면에서도 쓸 수 있어요.")
    st.markdown(home)
    st.markdown(f"""
**전략 구성 (기본 80 / 10 / 10)**
- **S-RIM 80%**: 현재가 ≤ w=0.8 가격에서 3회 분할매수, w=1 가격 근처에서 일부 매도. ROE가 k 아래로 떨어지면 정리. 물타기는 이 계좌에서만.
- **모멘텀 10%**: S-RIM 기준가 이하 + 52주 신고가 근처 + 120일선 위. +20% 절반 익절, 손절 -10%.
- **턴어라운드 10%**: 흑자전환·이익 개선 + 재무 건전 + 정상화 S-RIM 이하 + 바닥 탈출. 실적 재악화 시 매도, 손절 -15%.

**데이터**
- 재무: DART 주요계정 ({core.qlabel(data['quarters'][0])}까지) · 24시간마다 갱신
- 시세: {data['source']} · 10분~1시간마다 갱신
- 자본총계에는 비지배지분이 포함돼 있어 지배주주 기준 S-RIM보다 약간 높게 나올 수 있어요.
- 금융업(은행·보험·증권)은 재무 구조가 달라 결과를 참고만 하세요.

이 앱은 투자 판단을 돕는 도구이며, 투자 결정과 책임은 본인에게 있습니다.
""")


# ═══ 실행 ════════════════════════════════════════════════════
def run(p: Profile):
    st.set_page_config(page_title=p.title, page_icon="📈", layout=p.layout,
                       initial_sidebar_state="collapsed")
    ui.apply(p)

    top = st.columns([3, 1]) if not p.cards else [st.container(), st.container()]
    top[0].markdown(f"### 📈 {p.title}")

    key = _resolve_key()
    if not key:
        st.text_input("DART API 키", type="password", key="dart_key_input",
                      help="Streamlit Cloud의 Secrets에 DART_API_KEY로 저장하면 다시 입력하지 않아도 돼요")
        st.info("DART API 키를 입력하거나 Secrets에 저장해 주세요.")
        return

    with st.expander("기본 설정", expanded=False):
        sc = st.columns(2)
        k = sc[0].number_input("요구수익률 k (%)", 1.0, 20.0, st.session_state.get("k", 10.0), 0.1,
                               help="BBB- 회사채 5년 수익률. 한국신용평가·KIS채권평가 등에서 확인") / 100
        st.session_state["k"] = k * 100
        roe_label = sc[1].selectbox("ROE 기준", ["3년 가중평균 (3:2:1)", "최근 4분기"])
        roe_col = "ROE_3년가중" if roe_label.startswith("3년") else "ROE_TTM"
        w_ta = st.selectbox("턴어라운드 적정가 w", [0.8, 0.9, 1.0], index=0)

    if top[1].button("🔄 최신 데이터", width="stretch" if not p.cards else "stretch"):
        if st.session_state.get("loaded"):
            for fn in (core.load_financials, core.load_listing, core.fetch_prices, core.load_shares):
                fn.clear()
        st.session_state["loaded"] = True
        st.session_state["updated"] = dt.datetime.now().strftime("%m/%d %H:%M")

    if not st.session_state.get("loaded"):
        st.info("'🔄 최신 데이터'를 누르면 전 종목 재무·시세를 불러와요. 처음엔 1~3분 걸리고, "
                "이후 24시간은 바로 열립니다.")
        return

    try:
        with st.spinner("전 종목 재무·시세 불러오는 중… (처음 1~3분)"):
            data = load_data(key)
    except RuntimeError as e:
        st.error(str(e))
        return
    st.caption(f"업데이트 {st.session_state.get('updated', '-')} · 기준 분기 "
               f"{core.qlabel(data['quarters'][0])} · {data['source']}")

    tabs = st.tabs(list(p.tabs))
    with tabs[0]:
        srim = page_srim(p, data, k, roe_col)
    with tabs[1]:
        page_momentum(p, srim, k)
    with tabs[2]:
        page_turnaround(p, data, srim, k, w_ta)
    with tabs[3]:
        page_portfolio(p, data, srim, k, w_ta)
    with tabs[4]:
        page_help(p, data)
