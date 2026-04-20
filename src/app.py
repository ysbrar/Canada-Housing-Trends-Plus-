from __future__ import annotations

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.pipeline import build_all, GEO_CHOICES, ensure_dirs


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Canada Housing Trends",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ensure_dirs(PROJECT_ROOT)

# ── Colour palette ─────────────────────────────────────────────────────────────
_PALETTE = [
    "#2ca02c", "#1f77b4", "#ff7f0e", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2",
]

def city_color(geo: str, all_geos: list) -> str:
    idx = all_geos.index(geo) if geo in all_geos else 0
    return _PALETTE[idx % len(_PALETTE)]


# ── Load data ──────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data…")
def load_data() -> pd.DataFrame:
    return build_all(PROJECT_ROOT)


df = load_data()
if df.empty:
    st.error("Failed to load data. Check your internet connection or place CSVs in data/raw/.")
    st.stop()

all_cities = sorted(df["GEO"].unique())
date_min   = df["date"].min().date()
date_max   = df["date"].max().date()


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Controls")

    sel_cities = st.multiselect(
        "Geographies",
        options=all_cities,
        default=["Canada", "Toronto", "Vancouver", "Calgary"],
    )
    if not sel_cities:
        sel_cities = ["Canada"]

    dr = st.date_input("Date range", value=(date_min, date_max), min_value=date_min, max_value=date_max)
    start_date, end_date = dr if isinstance(dr, tuple) else (date_min, date_max)

    show_ma12        = st.checkbox("Show 12-mo moving average", value=True)
    show_annotations = st.checkbox("Show event annotations",    value=True)

    st.markdown("---")
    st.caption("Data: Statistics Canada (NHPI, CPI) · Bank of Canada. Index base: 2016 = 100.")


# ── Filter ─────────────────────────────────────────────────────────────────────
mask = (df["date"].dt.date >= start_date) & (df["date"].dt.date <= end_date)
dfv  = df.loc[mask & df["GEO"].isin(sel_cities)].copy()

# Key event annotations
EVENTS = [
    ("2017-04-01", "Ontario Fair Housing Plan"),
    ("2018-01-01", "B-20 Stress Test"),
    ("2020-03-01", "COVID-19 Onset"),
    ("2022-03-01", "BoC Rate Hike Cycle"),
]


# ── Title + metrics row ────────────────────────────────────────────────────────
st.title("🏠 Canada Housing Price Trends")
st.caption("New Housing Price Index (NHPI) · Statistics Canada Table 18-10-0205-01 · Index base: 2016 = 100")

cols = st.columns(min(len(sel_cities), 5))
for i, city in enumerate(sel_cities[:5]):
    g = dfv[dfv["GEO"] == city].sort_values("date").dropna(subset=["nhpi_index"])
    if g.empty:
        continue
    latest = g.iloc[-1]
    yoy    = latest["nhpi_yoy"]
    cols[i].metric(
        label=f"{city}",
        value=f"{latest['nhpi_index']:.1f}",
        delta=f"{yoy:+.1f}% YoY" if not np.isnan(yoy) else None,
    )

st.markdown("---")


# ════════════════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════════════════
tab_trend, tab_compare, tab_macro, tab_summary, tab_data = st.tabs([
    "📈 NHPI Trends",
    "🏙 City Comparison",
    "📊 Macro Context",
    "📝 Summary & Analysis",
    "📥 Data & Export",
])


# ── TAB 1 — NHPI Trends ───────────────────────────────────────────────────────
with tab_trend:
    st.subheader("Monthly NHPI")
    st.caption("Index of new housing contract prices (2016 = 100) with optional 12-month moving average.")

    fig = go.Figure()
    for geo in sel_cities:
        g   = dfv[dfv["GEO"] == geo].sort_values("date")
        col = city_color(geo, all_cities)
        fig.add_trace(go.Scatter(x=g["date"], y=g["nhpi_index"], name=geo,
                                 mode="lines", line=dict(width=2, color=col)))
        if show_ma12:
            fig.add_trace(go.Scatter(x=g["date"], y=g["nhpi_ma12"], name=f"{geo} MA12",
                                     mode="lines", line=dict(width=1.5, dash="dash", color=col),
                                     showlegend=False))

    if show_annotations:
        for ev_date, ev_label in EVENTS:
            fig.add_vline(x=ev_date, line_width=1, line_dash="dot", line_color="gray")
            fig.add_annotation(x=ev_date, yref="paper", y=1.04,
                               text=ev_label, showarrow=False, font=dict(size=10))

    fig.update_layout(height=420, hovermode="x unified", yaxis_title="Index (2016 = 100)",
                      legend=dict(orientation="h", y=-0.22), margin=dict(l=20, r=20, t=50, b=90))
    st.plotly_chart(fig, use_container_width=True)

    # YoY bar chart
    st.subheader("Year-over-Year Change (%)")
    st.caption("Green = price growth · Red = price decline vs. same month prior year.")

    fig_yoy = go.Figure()
    for geo in sel_cities:
        g = dfv[dfv["GEO"] == geo].dropna(subset=["nhpi_yoy"]).sort_values("date")
        colors = np.where(g["nhpi_yoy"] >= 0, "rgba(0,150,0,0.75)", "rgba(200,0,0,0.75)")
        fig_yoy.add_trace(go.Bar(x=g["date"], y=g["nhpi_yoy"], name=geo, marker_color=colors))

    fig_yoy.update_layout(height=360, hovermode="x unified", barmode="overlay",
                          yaxis_title="YoY %", legend=dict(orientation="h", y=-0.22),
                          margin=dict(l=20, r=20, t=20, b=90))
    st.plotly_chart(fig_yoy, use_container_width=True)


# ── TAB 2 — City Comparison ───────────────────────────────────────────────────
with tab_compare:
    st.subheader("Normalised Growth (rebased to 100 at start of date range)")
    st.caption("Removes the effect of different starting price levels so cumulative growth is directly comparable.")

    fig_norm = go.Figure()
    for geo in sel_cities:
        g = dfv[dfv["GEO"] == geo].sort_values("date").copy()
        first = g["nhpi_index"].dropna().iloc[0] if g["nhpi_index"].notna().any() else np.nan
        if np.isnan(first) or first == 0:
            continue
        g["rebased"] = g["nhpi_index"] / first * 100
        fig_norm.add_trace(go.Scatter(x=g["date"], y=g["rebased"], name=geo,
                                      mode="lines", line=dict(width=2, color=city_color(geo, all_cities))))

    fig_norm.add_hline(y=100, line_dash="dot", line_color="gray")
    fig_norm.update_layout(height=400, hovermode="x unified", yaxis_title="Index (start = 100)",
                           legend=dict(orientation="h", y=-0.22), margin=dict(l=20, r=20, t=20, b=90))
    st.plotly_chart(fig_norm, use_container_width=True)

    # YoY heatmap
    st.subheader("Average Annual YoY % — Heatmap")
    pivot_rows = []
    for geo in sel_cities:
        g = dfv[dfv["GEO"] == geo].dropna(subset=["nhpi_yoy"]).copy()
        if g.empty:
            continue
        g["year"] = g["date"].dt.year
        annual = g.groupby("year")["nhpi_yoy"].mean().reset_index()
        annual["GEO"] = geo
        pivot_rows.append(annual)

    if pivot_rows:
        pivot_mat = pd.concat(pivot_rows).pivot(index="GEO", columns="year", values="nhpi_yoy")
        fig_heat  = px.imshow(pivot_mat, color_continuous_scale="RdYlGn",
                              color_continuous_midpoint=0, aspect="auto",
                              labels=dict(color="YoY %"))
        fig_heat.update_layout(height=max(260, 40 + 32 * len(sel_cities)))
        st.plotly_chart(fig_heat, use_container_width=True)

    # Summary table
    st.subheader("Price Level Summary")
    rows = []
    for geo in sel_cities:
        g = dfv[dfv["GEO"] == geo].dropna(subset=["nhpi_index"]).sort_values("date")
        if g.empty:
            continue
        first, last = g["nhpi_index"].iloc[0], g["nhpi_index"].iloc[-1]
        yoy = g["nhpi_yoy"].dropna().iloc[-1] if g["nhpi_yoy"].notna().any() else np.nan
        rows.append({
            "City":          geo,
            "Latest NHPI":   f"{last:.1f}",
            "Peak":          f"{g['nhpi_index'].max():.1f}",
            "Latest YoY %":  f"{yoy:+.1f}%" if not np.isnan(yoy) else "—",
            "Total Change":  f"{(last - first) / first * 100:+.1f}%",
        })
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ── TAB 3 — Macro Context ─────────────────────────────────────────────────────
with tab_macro:
    st.subheader("CPI vs NHPI (Canada)")
    st.caption("Both normalised to 100 in January 2016. Divergence shows how much faster housing moved vs. general inflation.")

    macro = dfv.drop_duplicates("date")[["date", "cpi_index"]].sort_values("date")
    canada_nhpi = dfv[dfv["GEO"] == "Canada"].sort_values("date")

    fig_cpi = go.Figure()
    if not macro["cpi_index"].isna().all():
        fig_cpi.add_trace(go.Scatter(x=macro["date"], y=macro["cpi_index"],
                                     name="CPI (all-items)", mode="lines",
                                     line=dict(color="darkblue", width=2)))
    if not canada_nhpi.empty:
        fig_cpi.add_trace(go.Scatter(x=canada_nhpi["date"], y=canada_nhpi["nhpi_index"],
                                     name="Canada NHPI", mode="lines",
                                     line=dict(color="#2ca02c", width=2, dash="dash")))

    fig_cpi.update_layout(height=360, hovermode="x unified", yaxis_title="Index (2016 = 100)",
                          legend=dict(orientation="h", y=-0.22), margin=dict(l=20, r=20, t=20, b=90))
    st.plotly_chart(fig_cpi, use_container_width=True)

    # Policy rate
    rate_df = dfv.drop_duplicates("date")[["date", "policy_rate"]].dropna().sort_values("date")
    if not rate_df.empty:
        st.subheader("Bank of Canada Overnight Rate (%)")
        fig_rate = go.Figure()
        fig_rate.add_trace(go.Scatter(x=rate_df["date"], y=rate_df["policy_rate"],
                                      name="Overnight Rate", mode="lines", fill="tozeroy",
                                      fillcolor="rgba(220,220,255,0.4)",
                                      line=dict(color="#6633cc", width=2)))
        fig_rate.update_layout(height=300, hovermode="x unified", yaxis_title="Rate (%)",
                               margin=dict(l=20, r=20, t=20, b=40))
        st.plotly_chart(fig_rate, use_container_width=True)


# ── TAB 4 — Summary & Analysis ────────────────────────────────────────────────
with tab_summary:
    st.subheader("Summary & Analysis")
    st.caption("Auto-generated insights based on the data within your selected date range and cities.")

    # ── Overall national trend ─────────────────────────────────────────────
    st.markdown("### 🇨🇦 National Trend")
    can = dfv[dfv["GEO"] == "Canada"].dropna(subset=["nhpi_index"]).sort_values("date")
    if not can.empty:
        first_val  = can["nhpi_index"].iloc[0]
        last_val   = can["nhpi_index"].iloc[-1]
        total_chg  = (last_val - first_val) / first_val * 100
        peak_val   = can["nhpi_index"].max()
        peak_date  = can.loc[can["nhpi_index"].idxmax(), "date"].strftime("%B %Y")
        latest_yoy = can["nhpi_yoy"].dropna().iloc[-1] if can["nhpi_yoy"].notna().any() else np.nan
        latest_mo  = can["date"].iloc[-1].strftime("%B %Y")

        st.markdown(
            f"Canada's national NHPI **{'rose' if total_chg > 0 else 'fell'} {abs(total_chg):.1f}%** "
            f"over the selected period ({start_date.strftime('%b %Y')} → {end_date.strftime('%b %Y')}), "
            f"from an index of **{first_val:.1f}** to **{last_val:.1f}**. "
            f"The national index peaked at **{peak_val:.1f}** in **{peak_date}**. "
            f"As of {latest_mo}, the year-over-year change stands at "
            f"**{latest_yoy:+.1f}%**." if not np.isnan(latest_yoy) else "."
        )
    else:
        st.info("Select 'Canada' in the sidebar to see national trend analysis.")

    # ── Top and bottom performers ──────────────────────────────────────────
    st.markdown("### 🏆 City Performance")
    perf_rows = []
    for geo in sel_cities:
        g = dfv[dfv["GEO"] == geo].dropna(subset=["nhpi_index"]).sort_values("date")
        if len(g) < 2:
            continue
        first, last = g["nhpi_index"].iloc[0], g["nhpi_index"].iloc[-1]
        yoy = g["nhpi_yoy"].dropna().iloc[-1] if g["nhpi_yoy"].notna().any() else np.nan
        perf_rows.append({"geo": geo, "total_chg": (last - first) / first * 100, "yoy": yoy, "latest": last})

    if perf_rows:
        perf_df  = pd.DataFrame(perf_rows).sort_values("total_chg", ascending=False)
        top      = perf_df.iloc[0]
        bottom   = perf_df.iloc[-1]

        c1, c2 = st.columns(2)
        c1.success(
            f"**Strongest growth — {top['geo']}**\n\n"
            f"Total change: **{top['total_chg']:+.1f}%**  \n"
            f"Latest NHPI: **{top['latest']:.1f}**  \n"
            f"Latest YoY: **{top['yoy']:+.1f}%**" if not np.isnan(top['yoy']) else
            f"**Strongest growth — {top['geo']}**\n\nTotal change: **{top['total_chg']:+.1f}%**"
        )
        c2.error(
            f"**Weakest growth — {bottom['geo']}**\n\n"
            f"Total change: **{bottom['total_chg']:+.1f}%**  \n"
            f"Latest NHPI: **{bottom['latest']:.1f}**  \n"
            f"Latest YoY: **{bottom['yoy']:+.1f}%**" if not np.isnan(bottom['yoy']) else
            f"**Weakest growth — {bottom['geo']}**\n\nTotal change: **{bottom['total_chg']:+.1f}%**"
        )

        # Ranked table
        perf_display = perf_df.copy()
        perf_display["Total Change"]   = perf_display["total_chg"].map(lambda x: f"{x:+.1f}%")
        perf_display["Latest YoY %"]   = perf_display["yoy"].map(lambda x: f"{x:+.1f}%" if not np.isnan(x) else "—")
        perf_display["Latest NHPI"]    = perf_display["latest"].map(lambda x: f"{x:.1f}")
        perf_display = perf_display.rename(columns={"geo": "City"})
        st.dataframe(perf_display[["City", "Latest NHPI", "Total Change", "Latest YoY %"]],
                     use_container_width=True, hide_index=True)

    # ── Key events impact ──────────────────────────────────────────────────
    st.markdown("### 📌 Key Market Events")

    event_notes = {
        "Ontario Fair Housing Plan (Apr 2017)": (
            "The Ontario government introduced 16 measures to cool the housing market, including a 15% foreign buyer tax "
            "in the Greater Golden Horseshoe. Toronto's NHPI growth slowed noticeably in the months following, though "
            "prices did not fall significantly — demand quickly rebounded."
        ),
        "B-20 Mortgage Stress Test (Jan 2018)": (
            "OSFI's revised mortgage stress test required all insured and uninsured borrowers to qualify at the greater of "
            "5.25% or their contract rate plus 2%. This reduced purchasing power for many buyers and contributed to a "
            "cooling period in Toronto and Vancouver through 2018–2019."
        ),
        "COVID-19 Onset (Mar 2020)": (
            "Despite an initial dip in early 2020, housing markets rebounded sharply by late 2020 and into 2021. "
            "Remote work drove demand for larger homes and suburban/smaller-city markets (Hamilton, Ottawa, Kitchener) "
            "which saw some of the strongest growth in the dataset. National NHPI accelerated to double-digit YoY growth."
        ),
        "BoC Rate Hike Cycle (Mar 2022)": (
            "The Bank of Canada raised the overnight rate from 0.25% to 4.25% between March 2022 and early 2023 — "
            "the fastest tightening cycle in decades. This sharply increased borrowing costs and caused NHPI to pull back "
            "from peak levels in most markets, particularly in rate-sensitive cities like Toronto and Hamilton."
        ),
    }

    for event, note in event_notes.items():
        with st.expander(f"📍 {event}"):
            st.write(note)

    # ── CPI vs NHPI divergence ─────────────────────────────────────────────
    st.markdown("### 💹 Housing vs. General Inflation")
    can2 = dfv[dfv["GEO"] == "Canada"].dropna(subset=["nhpi_index", "cpi_index"]).sort_values("date")
    if not can2.empty:
        nhpi_chg = (can2["nhpi_index"].iloc[-1] / can2["nhpi_index"].iloc[0] - 1) * 100
        cpi_chg  = (can2["cpi_index"].iloc[-1]  / can2["cpi_index"].iloc[0]  - 1) * 100
        gap      = nhpi_chg - cpi_chg
        st.markdown(
            f"Over the selected period, Canada's NHPI rose **{nhpi_chg:.1f}%** while the CPI rose **{cpi_chg:.1f}%** — "
            f"a gap of **{gap:.1f} percentage points**. "
            f"{'New housing prices outpaced general inflation, indicating real price appreciation beyond cost-of-living increases.' if gap > 0 else 'General inflation outpaced new housing prices over this period.'}"
        )
    else:
        st.info("Select 'Canada' in the sidebar to see the CPI vs. NHPI divergence analysis.")


# ── TAB 5 — Data & Export ─────────────────────────────────────────────────────
with tab_data:
    st.subheader("Filtered Dataset")
    st.caption(f"{len(dfv):,} rows · {dfv['GEO'].nunique()} geograph{'y' if dfv['GEO'].nunique() == 1 else 'ies'} · {start_date} → {end_date}")

    display_cols = [c for c in ["date", "GEO", "nhpi_index", "nhpi_ma12", "nhpi_yoy", "nhpi_mom", "cpi_index", "policy_rate"] if c in dfv.columns]
    st.dataframe(dfv[display_cols].sort_values(["GEO", "date"]).reset_index(drop=True), use_container_width=True)

    c1, c2 = st.columns(2)
    c1.download_button("⬇ Download CSV", data=dfv[display_cols].to_csv(index=False).encode(),
                       file_name="nhpi_filtered.csv", mime="text/csv")

    def build_summary(data: pd.DataFrame) -> str:
        lines = ["Canada Housing Price Trends — Summary", "=" * 45, ""]
        for geo, g in data.groupby("GEO"):
            g = g.dropna(subset=["nhpi_index"]).sort_values("date")
            if g.empty:
                continue
            first, last = g["nhpi_index"].iloc[0], g["nhpi_index"].iloc[-1]
            yoy  = g["nhpi_yoy"].dropna().iloc[-1] if g["nhpi_yoy"].notna().any() else float("nan")
            peak = g["nhpi_index"].max()
            peak_date = g.loc[g["nhpi_index"].idxmax(), "date"].strftime("%b %Y")
            lines += [
                f"{geo}",
                f"  Period  : {g['date'].iloc[0].date()} → {g['date'].iloc[-1].date()}",
                f"  NHPI    : {first:.1f} → {last:.1f}  ({(last-first)/first*100:+.1f}%)",
                f"  Peak    : {peak:.1f} ({peak_date})",
                f"  YoY     : {yoy:+.1f}%" if not np.isnan(yoy) else "  YoY     : —",
                "",
            ]
        return "\n".join(lines)

    c2.download_button("⬇ Download Summary TXT", data=build_summary(dfv).encode(),
                       file_name="nhpi_summary.txt", mime="text/plain")

st.markdown("---")
st.caption("NHPI = New Housing Price Index (contract price, new builds only). Source: Statistics Canada 18-10-0205-01, 18-10-0004-01; Bank of Canada Valet API.")
