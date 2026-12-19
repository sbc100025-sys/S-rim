"""기기별 화면 설정 — 갤럭시 탭 S8 / 아이폰 15"""

from __future__ import annotations

import html
from dataclasses import dataclass

import pandas as pd
import streamlit as st


@dataclass(frozen=True)
class Profile:
    key: str
    title: str
    layout: str          # set_page_config layout
    side_filters: bool   # 필터를 왼쪽 패널에 고정 (태블릿)
    cards: bool          # 결과를 카드로 (폰)
    table_height: int
    chart_height: int
    max_cards: int
    tabs: tuple


TAB_S8 = Profile(
    key="tab", title="S-RIM 퀀트 · Tab S8", layout="wide", side_filters=True, cards=False,
    table_height=620, chart_height=320, max_cards=0,
    tabs=("📊 S-RIM (80%)", "🚀 모멘텀", "🔄 턴어라운드", "💼 포트폴리오", "❔ 도움말"),
)

IPHONE15 = Profile(
    key="phone", title="S-RIM 퀀트", layout="centered", side_filters=False, cards=True,
    table_height=380, chart_height=220, max_cards=20,
    tabs=("S-RIM", "모멘텀", "턴어라운드", "포트폴리오", "도움말"),
)

_COMMON = """
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {display:none !important;}
[data-testid="stHeader"] {height:0; background:transparent;}
.card {border:1px solid rgba(128,128,128,.25); border-radius:14px; padding:12px 14px; margin:0 0 10px;
       background:rgba(128,128,128,.06);}
.card .t {display:flex; justify-content:space-between; align-items:center; gap:8px;}
.card .n {font-weight:700; font-size:1.02rem;}
.card .c {opacity:.55; font-size:.8rem; margin-left:4px;}
.card .b {font-size:.75rem; padding:2px 8px; border-radius:999px; background:#2563eb22; color:#2563eb;
          white-space:nowrap;}
.card .b.buy {background:#16a34a22; color:#16a34a;}
.card .b.sell {background:#dc262622; color:#dc2626;}
.card .m {margin-top:6px; font-size:.9rem; line-height:1.5;}
.card .s {margin-top:4px; font-size:.8rem; opacity:.7;}
.up {color:#16a34a; font-weight:600;} .dn {color:#dc2626; font-weight:600;}
</style>
"""

_PHONE = """
<style>
/* iPhone 15 (393pt 폭) */
.block-container {padding:0.8rem 0.8rem calc(env(safe-area-inset-bottom) + 4rem) !important; max-width:100% !important;}
/* 16px 미만이면 iOS Safari가 입력할 때 화면을 확대함 */
input, textarea, select, [data-baseweb="select"] * {font-size:16px !important;}
.stButton button, .stDownloadButton button {min-height:44px; width:100%; font-size:16px;}
[data-baseweb="tab-list"] {gap:2px; overflow-x:auto; scrollbar-width:none;}
[data-baseweb="tab"] {padding:8px 10px !important; font-size:15px;}
h1 {font-size:1.45rem !important;} h2, h3 {font-size:1.15rem !important;}
[data-testid="stMetricValue"] {font-size:1.25rem;}
[data-testid="stSlider"] {padding:0 6px;}
</style>
"""

_TAB = """
<style>
/* Galaxy Tab S8 (가로 1280 / 세로 800 CSS px) */
.block-container {padding:1.2rem 1.6rem 3rem !important; max-width:1500px !important;}
html, body, [class*="css"] {font-size:16px;}
.stButton button, .stDownloadButton button {min-height:48px; font-size:16px;}
input, textarea, select {font-size:16px !important;}
[data-baseweb="tab"] {padding:12px 18px !important; font-size:17px;}
.filters {position:sticky; top:1rem;}
</style>
"""


def apply(profile: Profile) -> None:
    st.markdown(_COMMON + (_PHONE if profile.cards else _TAB), unsafe_allow_html=True)


def split(profile: Profile):
    """(필터 영역, 결과 영역). 태블릿은 좌우, 폰은 접이식 필터 + 아래 결과"""
    if profile.side_filters:
        left, right = st.columns([1, 2.7], gap="large")
        return left.container(border=True), right
    return st.expander("필터 · 설정", expanded=False), st.container()


def fmt(v, digits=0, suffix=""):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    return f"{v:,.{digits}f}{suffix}"


def pct_span(v):
    if v is None or pd.isna(v):
        return "-"
    cls = "up" if v >= 0 else "dn"
    return f'<span class="{cls}">{v:+.1f}%</span>'


def card(name, code, badge, main_html, sub="", tone=""):
    st.markdown(
        f'<div class="card"><div class="t"><div><span class="n">{html.escape(str(name))}</span>'
        f'<span class="c">{code}</span></div><span class="b {tone}">{html.escape(str(badge))}</span></div>'
        f'<div class="m">{main_html}</div>' + (f'<div class="s">{sub}</div>' if sub else "") + "</div>",
        unsafe_allow_html=True,
    )


def results(profile: Profile, df: pd.DataFrame, cols: list, compact_cols: list,
            card_fn, colcfg: dict | None = None, file_name="result.csv"):
    """태블릿: 전체 표 / 폰: 카드 + 간단 표"""
    if df.empty:
        st.info("조건에 맞는 종목이 없어요. 필터를 완화해 보세요.")
        return
    if profile.cards:
        for _, r in df.head(profile.max_cards).iterrows():
            card_fn(r)
        if len(df) > profile.max_cards:
            st.caption(f"상위 {profile.max_cards}개만 카드로 표시 · 전체는 아래 표")
        with st.expander(f"표로 보기 ({len(df)}종목)"):
            st.dataframe(df[compact_cols], hide_index=True, height=profile.table_height,
                         column_config=colcfg)
    else:
        st.dataframe(df[cols], hide_index=True, height=profile.table_height,
                     column_config=colcfg, width="stretch")
    st.download_button("CSV 저장", df[cols].to_csv(index=False).encode("utf-8-sig"),
                       file_name, "text/csv")
