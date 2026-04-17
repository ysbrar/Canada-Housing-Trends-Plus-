"""
app.py — Streamlit dashboard for Canada Housing Price Trends.

Run:  streamlit run src/app.py
(from the project root, or use .venv/bin/streamlit run src/app.py)
"""
from __future__ import annotations

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.pipeline   import build_all, GEO_CHOICES, ensure_dirs
from src.forecasting import compare_models, fit_sarima, fit_ets


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Canada Housing Trends+",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ensure_dirs(PROJECT_ROOT)

# ── Colour palette for up to 17 cities ────────────────────────────────────────
_PALETTE = [
    "#2ca02c", "#1f77b4", "#ff7f0e", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2",
]

def geo_color(geo: str, all_geos: list[str]) -> str:
    idx = all_geos.index(geo) if geo in all_geos else 0
    return _PALETTE[idx % len(_PALETTE)]


# ── Data loading ───────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading housing data…")
def load_data() -> pd.DataFrame:
    return build_all(PROJECT_ROOT)


df = load_data()
if df.empty:
    st.error("❌ Failed to load data. Check your internet connection or place the CSV files in data/raw/.")
    st.stop()

all_cities = sorted(df["GEO"].unique())
date_min   = df["date"].min().date()
date_max   = df["date"].max().date()


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🗂 Controls")

    sel_cities = st.multiselect(
        "Geographies",
        options=all_cities,
        default=["Canada", "Toronto", "Vancouver", "Calgary"],
    )
    if not sel_cities:
        sel_cities = ["Canada"]

    dr = st.date_input(
        "Date range",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
    )
    start_date, end_date = (dr if isinstance(dr, tuple) else (date_min, date_max))

    st.markdown("---")
    show_annotations = st.checkbox("Show event annotations", value=True)
    show_ma12        = st.checkbox("Show 12-mo moving average", value=True)

    st.markdown("---")
    st.caption(
        "Data: Statistics Canada (NHPI · CPI) and Bank of Canada. "
        "NHPI base: 2016 = 100."
    )


# ── Filtered data ──────────────────────────────────────────────────────────────
mask = (df["date"].dt.date >= start_date) & (df["date"].dt.date <= end_date)
dfv  = df.loc[mask & df["GEO"].isin(sel_cities)].copy()


# ── Title ──────────────────────────────────────────────────────────────────────
st.title("🏠 Canada Housing Price Trends — Interactive Dashboard")
st.caption(
    "New Housing Price Index (NHPI) for Canada and major cities · "
    "Statistics Canada Table 18-10-0205-01"
)

# ── Summary metrics row ────────────────────────────────────────────────────────
def _latest_stats(geo: str) -> dict:
    g = dfv[dfv["GEO"] == geo].sort_values("date")
    if g.empty:
        return {}
    latest = g.iloc[-1]
    return {
        "nhpi":     latest["nhpi_index"],
        "yoy":      latest["nhpi_yoy"],
        "date":     latest["date"].strftime("%b %Y"),
    }

if sel_cities:
    cols = st.columns(min(len(sel_cities), 5))
    for i, city in enumerate(sel_cities[:5]):
        stats = _latest_stats(city)
        if stats:
            yoy = stats.get("yoy", np.nan)
            delta_str = f"{yoy:+.1f}% YoY" if not np.isnan(yoy) else ""
            cols[i].metric(
                label=f"**{city}** — {stats['date']}",
                value=f"{stats['nhpi']:.1f}",
                delta=delta_str,
            )

st.markdown("---")


# ════════════════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════════════════
tab_trend, tab_compare, tab_forecast, tab_macro, tab_data = st.tabs([
    "📈 NHPI Trends",
    "🏙 City Comparison",
    "🔮 Forecast",
    "📊 Macro Context",
    "📥 Data & Export",
])


# ────────────────────────────────────────────────────────────────────────────────
# TAB 1 — NHPI Trends
# ────────────────────────────────────────────────────────────────────────────────
with tab_trend:
    st.subheader("New Housing Price Index (NHPI)")
    st.caption(
        "Monthly NHPI (2016 = 100) with optional 12-month moving average. "
        "Includes 'Total (house and land)' structure type."
    )

    fig = go.Figure()
    for geo in sel_cities:
        g = dfv[dfv["GEO"] == geo].sort_values("date")
        if g.empty:
            continue
        col = geo_color(geo, all_cities)
        fig.add_trace(go.Scatter(
            x=g["date"], y=g["nhpi_index"],
            name=f"{geo}",
            mode="lines",
            line=dict(width=2, color=col),
        ))
        if show_ma12:
            fig.add_trace(go.Scatter(
                x=g["date"], y=g["nhpi_ma12"],
                name=f"{geo} — 12-mo MA",
                mode="lines",
                line=dict(width=1.5, dash="dash", color=col),
                showlegend=False,
            ))

    _EVENTS = [
        ("2017-04-01", "Ontario Fair Housing Plan"),
        ("2018-01-01", "Mortgage stress test (B-20)"),
        ("2020-03-01", "COVID-19 onset"),
        ("2022-03-01", "BoC rate hike cycle begins"),
    ]
    if show_annotations:
        for ev_date, ev_label in _EVENTS:
            fig.add_vline(x=ev_date, line_width=1, line_dash="dot", line_color="gray")
            fig.add_annotation(
                x=ev_date, yref="paper", y=1.04,
                text=ev_label, showarrow=False, font=dict(size=10),
            )

    fig.update_layout(
        height=440, hovermode="x unified",
        yaxis_title="Index (2016 = 100)",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=20, r=20, t=50, b=80),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── YoY bar chart ──────────────────────────────────────────────────────
    st.subheader("Year-over-Year Change (%)")
    st.caption("Monthly NHPI vs. same month prior year. Green = growth · Red = decline.")

    fig_yoy = go.Figure()
    for geo in sel_cities:
        g = dfv[dfv["GEO"] == geo].dropna(subset=["nhpi_yoy"]).sort_values("date")
        if g.empty:
            continue
        colors = np.where(g["nhpi_yoy"] >= 0, "rgba(0,150,0,0.75)", "rgba(200,0,0,0.75)")
        fig_yoy.add_trace(go.Bar(
            x=g["date"], y=g["nhpi_yoy"],
            name=geo,
            marker_color=colors,
        ))

    fig_yoy.update_layout(
        height=380, hovermode="x unified", barmode="overlay",
        yaxis_title="YoY %",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=20, r=20, t=20, b=80),
    )
    st.plotly_chart(fig_yoy, use_container_width=True)


# ────────────────────────────────────────────────────────────────────────────────
# TAB 2 — City Comparison
# ────────────────────────────────────────────────────────────────────────────────
with tab_compare:

    st.subheader("Normalised Price Growth (rebased to 100 at start of selection)")
    st.caption(
        "All cities rebased to 100 at the beginning of the selected date range, "
        "making cumulative growth directly comparable across markets."
    )

    fig_norm = go.Figure()
    for geo in sel_cities:
        g = dfv[dfv["GEO"] == geo].sort_values("date").copy()
        if g.empty:
            continue
        first_val = g["nhpi_index"].dropna().iloc[0] if g["nhpi_index"].notna().any() else np.nan
        if np.isnan(first_val) or first_val == 0:
            continue
        g["rebased"] = g["nhpi_index"] / first_val * 100
        fig_norm.add_trace(go.Scatter(
            x=g["date"], y=g["rebased"],
            name=geo, mode="lines",
            line=dict(width=2, color=geo_color(geo, all_cities)),
        ))

    fig_norm.add_hline(y=100, line_dash="dot", line_color="gray")
    fig_norm.update_layout(
        height=420, hovermode="x unified",
        yaxis_title="Index (start = 100)",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=20, r=20, t=20, b=80),
    )
    st.plotly_chart(fig_norm, use_container_width=True)

    # ── YoY heatmap ───────────────────────────────────────────────────────
    st.subheader("YoY % Change — Heatmap Across Cities")
    st.caption("Each row = city, each column = year. Colour = average annual YoY % change.")

    pivot_data = []
    for geo in sel_cities:
        g = dfv[dfv["GEO"] == geo].dropna(subset=["nhpi_yoy"]).copy()
        if g.empty:
            continue
        g["year"] = g["date"].dt.year
        annual    = g.groupby("year")["nhpi_yoy"].mean().reset_index()
        annual["GEO"] = geo
        pivot_data.append(annual)

    if pivot_data:
        pivot_df  = pd.concat(pivot_data, ignore_index=True)
        pivot_mat = pivot_df.pivot(index="GEO", columns="year", values="nhpi_yoy")

        fig_heat = px.imshow(
            pivot_mat,
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            aspect="auto",
            labels=dict(color="YoY %"),
            title="Average Annual YoY % Change",
        )
        fig_heat.update_layout(height=max(280, 50 + 30 * len(sel_cities)))
        st.plotly_chart(fig_heat, use_container_width=True)

    # ── Price level table ─────────────────────────────────────────────────
    st.subheader("Current Price Level Summary")
    summary_rows = []
    for geo in sel_cities:
        g = dfv[dfv["GEO"] == geo].sort_values("date").dropna(subset=["nhpi_index"])
        if g.empty:
            continue
        first = g["nhpi_index"].iloc[0]
        last  = g["nhpi_index"].iloc[-1]
        change = (last - first) / first * 100
        latest_yoy = g["nhpi_yoy"].dropna().iloc[-1] if g["nhpi_yoy"].notna().any() else np.nan
        peak  = g["nhpi_index"].max()
        trough = g["nhpi_index"].min()
        summary_rows.append({
            "City":                geo,
            "Latest NHPI":         f"{last:.1f}",
            "Peak":                f"{peak:.1f}",
            "Latest YoY %":        f"{latest_yoy:+.1f}%" if not np.isnan(latest_yoy) else "—",
            f"Change since {start_date.year}": f"{change:+.1f}%",
        })
    if summary_rows:
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)


# ────────────────────────────────────────────────────────────────────────────────
# TAB 3 — Forecast
# ────────────────────────────────────────────────────────────────────────────────
with tab_forecast:
    st.subheader("12-Month Forecast")
    st.caption(
        "SARIMA uses auto-selected (p,d,q)(P,D,Q,12) order via AIC. "
        "Holt-Winters ETS uses additive trend with auto-selected seasonality. "
        "Backtested on last 12 months — lower RMSE = recommended model."
    )

    fc_city = st.selectbox("Select city to forecast", options=sel_cities, key="fc_city")
    fc_series = (
        df[df["GEO"] == fc_city]
        .set_index("date")["nhpi_index"]
        .sort_index()
    )

    if len(fc_series.dropna()) < 24:
        st.warning(f"Not enough data to forecast for {fc_city} (need ≥ 24 months).")
    else:
        with st.spinner("Fitting models and back-testing…"):
            try:
                result = compare_models(fc_series, holdout_months=12, steps=12)
            except Exception as e:
                st.error(f"Forecasting failed: {e}")
                result = None

        if result:
            best   = result["best_model"]
            s_rmse = result["sarima_rmse"]
            e_rmse = result["ets_rmse"]

            # Metrics row
            m1, m2, m3 = st.columns(3)
            m1.metric("Recommended model", best)
            m2.metric(
                "SARIMA 12-mo holdout RMSE",
                f"{s_rmse:.2f}" if not np.isnan(s_rmse) else "N/A",
            )
            m3.metric(
                "ETS 12-mo holdout RMSE",
                f"{e_rmse:.2f}" if not np.isnan(e_rmse) else "N/A",
            )

            show_both = st.checkbox("Overlay both model forecasts", value=False)

            fig_fc = go.Figure()

            # Historical data
            hist = fc_series.dropna()
            fig_fc.add_trace(go.Scatter(
                x=hist.index, y=hist.values,
                name=f"{fc_city} — Historical",
                mode="lines",
                line=dict(color="#1f77b4", width=2),
            ))

            def _add_forecast_trace(fc_df, name, color, show_ci=True):
                fig_fc.add_trace(go.Scatter(
                    x=fc_df["date"], y=fc_df["forecast"],
                    name=name, mode="lines",
                    line=dict(color=color, width=2),
                ))
                if show_ci:
                    fig_fc.add_trace(go.Scatter(
                        x=pd.concat([fc_df["date"], fc_df["date"][::-1]]),
                        y=pd.concat([fc_df["upper"], fc_df["lower"][::-1]]),
                        fill="toself",
                        fillcolor=f"rgba(255,165,0,0.18)",
                        line=dict(color="rgba(0,0,0,0)"),
                        name=f"{name} 95% CI",
                        showlegend=True,
                    ))

            if show_both:
                _add_forecast_trace(result["sarima_fc"], "SARIMA Forecast", "#ff7f0e", show_ci=False)
                _add_forecast_trace(result["ets_fc"],    "ETS Forecast",    "#9467bd", show_ci=True)
            else:
                fc_df = result["sarima_fc"] if best == "SARIMA" else result["ets_fc"]
                _add_forecast_trace(fc_df, f"{best} Forecast", "#ff7f0e", show_ci=True)

            fig_fc.update_layout(
                height=420, hovermode="x unified",
                title=f"12-Month NHPI Forecast — {fc_city}",
                yaxis_title="Index (2016 = 100)",
                legend=dict(orientation="h", y=-0.2),
                margin=dict(l=20, r=20, t=50, b=80),
            )
            st.plotly_chart(fig_fc, use_container_width=True)

            # Model details expander
            with st.expander("📋 Model details"):
                sm = result["sarima_meta"]
                em = result["ets_meta"]
                c1, c2 = st.columns(2)
                c1.markdown(
                    f"**SARIMA**\n"
                    f"- Order: {sm['order']}\n"
                    f"- Seasonal: {sm['seasonal_order']}\n"
                    f"- AIC: {sm['aic']}\n"
                    f"- Holdout RMSE: {sm.get('holdout_rmse', '—')}"
                )
                c2.markdown(
                    f"**Holt-Winters ETS**\n"
                    f"- Seasonal mode: {em['seasonal']}\n"
                    f"- AIC: {em['aic']}\n"
                    f"- Holdout RMSE: {em.get('holdout_rmse', '—')}"
                )

            # Forecast table
            fc_table = result["sarima_fc"] if best == "SARIMA" else result["ets_fc"]
            fc_table = fc_table.copy()
            fc_table["date"] = fc_table["date"].dt.strftime("%b %Y")
            fc_table.columns = ["Month", "Forecast", "Lower 95%", "Upper 95%"]
            for col in ["Forecast", "Lower 95%", "Upper 95%"]:
                fc_table[col] = fc_table[col].round(2)
            st.dataframe(fc_table, use_container_width=True, hide_index=True)


# ────────────────────────────────────────────────────────────────────────────────
# TAB 4 — Macro Context
# ────────────────────────────────────────────────────────────────────────────────
with tab_macro:
    st.subheader("Consumer Price Index (CPI) vs NHPI")
    st.caption(
        "Both indices normalised to 100 in January 2016. "
        "Divergence between CPI and NHPI shows how much faster housing prices "
        "moved relative to general inflation."
    )

    macro = dfv.drop_duplicates(subset=["date"])[["date", "cpi_index"]].sort_values("date")

    fig_cpi = go.Figure()
    # CPI line
    fig_cpi.add_trace(go.Scatter(
        x=macro["date"], y=macro["cpi_index"],
        name="CPI (all-items)", mode="lines",
        line=dict(color="darkblue", width=2),
    ))
    # NHPI for Canada if available
    can = dfv[dfv["GEO"] == "Canada"].sort_values("date")
    if not can.empty:
        fig_cpi.add_trace(go.Scatter(
            x=can["date"], y=can["nhpi_index"],
            name="Canada NHPI", mode="lines",
            line=dict(color="#2ca02c", width=2, dash="dash"),
        ))

    fig_cpi.update_layout(
        height=380, hovermode="x unified",
        yaxis_title="Index (2016 = 100)",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=20, r=20, t=20, b=80),
    )
    st.plotly_chart(fig_cpi, use_container_width=True)

    # Policy rate chart
    rate_df = dfv.drop_duplicates(subset=["date"])[["date", "policy_rate"]].dropna().sort_values("date")
    if not rate_df.empty:
        st.subheader("Bank of Canada Target Overnight Rate (%)")
        fig_rate = go.Figure()
        fig_rate.add_trace(go.Scatter(
            x=rate_df["date"], y=rate_df["policy_rate"],
            name="Overnight Rate %", mode="lines",
            fill="tozeroy", fillcolor="rgba(220,220,255,0.4)",
            line=dict(color="#6633cc", width=2),
        ))
        fig_rate.update_layout(
            height=300, hovermode="x unified",
            yaxis_title="Rate (%)",
            margin=dict(l=20, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_rate, use_container_width=True)

    # Correlation between policy rate and NHPI YoY
    if not rate_df.empty and not dfv.empty:
        st.subheader("Correlation: Policy Rate vs NHPI YoY %")
        st.caption("Scatter of monthly overnight rate vs NHPI YoY change. Typically shows inverse relationship with a lag.")

        can_yoy = (
            dfv[dfv["GEO"] == "Canada"][["date", "nhpi_yoy"]]
            .dropna()
            .merge(rate_df, on="date", how="inner")
        )
        if not can_yoy.empty:
            fig_scatter = px.scatter(
                can_yoy, x="policy_rate", y="nhpi_yoy",
                trendline="ols",
                labels={"policy_rate": "Overnight Rate (%)", "nhpi_yoy": "NHPI YoY % (Canada)"},
                color_discrete_sequence=["#1f77b4"],
            )
            fig_scatter.update_layout(height=320, margin=dict(l=20, r=20, t=20, b=40))
            st.plotly_chart(fig_scatter, use_container_width=True)


# ────────────────────────────────────────────────────────────────────────────────
# TAB 5 — Data & Export
# ────────────────────────────────────────────────────────────────────────────────
with tab_data:
    st.subheader("Filtered Dataset")
    st.caption(f"{len(dfv):,} rows · {dfv['GEO'].nunique()} geograph{'y' if dfv['GEO'].nunique()==1 else 'ies'} · {start_date} → {end_date}")

    display_cols = ["date", "GEO", "nhpi_index", "nhpi_ma12", "nhpi_yoy", "nhpi_mom", "cpi_index", "policy_rate"]
    display_cols = [c for c in display_cols if c in dfv.columns]
    st.dataframe(
        dfv[display_cols].sort_values(["GEO", "date"]).reset_index(drop=True),
        use_container_width=True,
    )

    col_a, col_b = st.columns(2)

    # CSV download
    csv_bytes = dfv[display_cols].to_csv(index=False).encode("utf-8")
    col_a.download_button(
        "⬇ Download filtered data (CSV)",
        data=csv_bytes,
        file_name="nhpi_filtered.csv",
        mime="text/csv",
    )

    # Summary text download
    def _quick_summary(data: pd.DataFrame) -> str:
        lines = ["Canada Housing Price Trends — Quick Summary", "=" * 50, ""]
        for geo, g in data.groupby("GEO"):
            g = g.dropna(subset=["nhpi_index"]).sort_values("date")
            if g.empty:
                continue
            first      = g["nhpi_index"].iloc[0]
            last       = g["nhpi_index"].iloc[-1]
            change_pct = (last - first) / first * 100
            yoy        = g["nhpi_yoy"].dropna().iloc[-1] if g["nhpi_yoy"].notna().any() else float("nan")
            peak_val   = g["nhpi_index"].max()
            peak_date  = g.loc[g["nhpi_index"].idxmax(), "date"].strftime("%b %Y")
            lines.append(f"{geo}")
            lines.append(f"  Period  : {g['date'].iloc[0].date()} → {g['date'].iloc[-1].date()}")
            lines.append(f"  NHPI    : {first:.1f} → {last:.1f}  ({change_pct:+.1f}%)")
            lines.append(f"  Peak    : {peak_val:.1f}  ({peak_date})")
            if not np.isnan(yoy):
                lines.append(f"  Latest YoY: {yoy:+.1f}%")
            lines.append("")
        return "\n".join(lines)

    summary_bytes = _quick_summary(dfv).encode("utf-8")
    col_b.download_button(
        "⬇ Download summary (TXT)",
        data=summary_bytes,
        file_name="nhpi_summary.txt",
        mime="text/plain",
    )

st.markdown("---")
st.caption(
    "NHPI measures new residential construction prices (contract price). "
    "Data source: Statistics Canada Tables 18-10-0205-01 (NHPI) and 18-10-0004-01 (CPI); "
    "Bank of Canada Valet API. All indices normalised to 2016 = 100."
)
