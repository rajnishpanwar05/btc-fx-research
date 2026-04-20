from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"

ACCENT = "#d96c06"
TEAL = "#0f766e"
NAVY = "#0f172a"
SAND = "#f4efe6"
ROSE = "#9f1239"
SLATE = "#475569"


def load_csv(name: str) -> pd.DataFrame:
    path = TABLES / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_data() -> dict[str, pd.DataFrame | str]:
    payload: dict[str, pd.DataFrame | str] = {
        "econ": load_csv("05_static_diagnostic.csv"),
        "ml": load_csv("06_ml_static_diagnostic.csv"),
        "dl": load_csv("07_dl_static_diagnostic.csv"),
        "btc_corr": load_csv("03_eda_btc_spearman_corr.csv"),
        "conditional_fx": load_csv("03_eda_conditional_fx_corr.csv"),
        "etf_shift": load_csv("03_eda_pre_post_etf.csv"),
        "tail_risk": load_csv("03_eda_tail_risk.csv"),
        "findings": load_csv("09_project_findings_table.csv"),
        "data_quality": (TABLES / "02_data_quality_report.txt").read_text() if (TABLES / "02_data_quality_report.txt").exists() else "",
        "eda_memo": (TABLES / "03_eda_decision_memo.txt").read_text() if (TABLES / "03_eda_decision_memo.txt").exists() else "",
        "findings_summary": (TABLES / "09_project_findings_summary.txt").read_text() if (TABLES / "09_project_findings_summary.txt").exists() else "",
    }
    return payload


def normalize_target(value: str) -> str:
    mapping = {
        "Return (1d)": "btc_return_1d",
        "Volatility (1d)": "btc_vol_1d_fwd",
        "Volatility (7d)": "btc_vol_7d_fwd",
        "Volatility (30d)": "btc_vol_30d_fwd",
    }
    return mapping.get(value, value)


def display_target(value: str) -> str:
    mapping = {
        "btc_return_1d": "BTC Return (1D)",
        "btc_vol_1d_fwd": "BTC Forward Volatility (1D)",
        "btc_vol_7d_fwd": "BTC Forward Volatility (7D)",
        "btc_vol_30d_fwd": "BTC Forward Volatility (30D)",
    }
    return mapping.get(value, value)


def normalize_da(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if s.dropna().empty:
        return s
    return s.where(s > 1.0, s * 100.0)


def prep_model_table(df: pd.DataFrame, family: str) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["family"] = family
    out["target_norm"] = out["target"].map(normalize_target)
    if "da" in out.columns:
        out["da_pct"] = normalize_da(out["da"])
    else:
        out["da_pct"] = pd.NA
    if "ic" in out.columns:
        ic_numeric = pd.to_numeric(out["ic"], errors="coerce").fillna(0.0)
        # Plotly marker size must be non-negative, so scale absolute IC into a stable visual range.
        out["bubble_size"] = ic_numeric.abs().clip(lower=0.01) * 100.0
    else:
        out["bubble_size"] = 1.0
    return out


def top_n(df: pd.DataFrame, target: str, n: int = 8) -> pd.DataFrame:
    if df.empty:
        return df
    subset = df[df["target_norm"] == target].copy()
    return subset.sort_values("rmse").head(n)


def apply_theme() -> None:
    st.set_page_config(
        page_title="BTC-FX Research Dashboard",
        page_icon="chart_with_upwards_trend",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap');
        :root {{
            --bg: {SAND};
            --card: rgba(255,255,255,0.76);
            --ink: {NAVY};
            --muted: {SLATE};
            --accent: {ACCENT};
            --accent-2: {TEAL};
            --line: rgba(15,23,42,0.08);
        }}
        .stApp {{
            background:
              radial-gradient(circle at 12% 18%, rgba(217,108,6,0.14), transparent 28%),
              radial-gradient(circle at 82% 12%, rgba(15,118,110,0.12), transparent 26%),
              linear-gradient(180deg, #fbf6ee 0%, #f2ece3 100%);
            color: var(--ink);
        }}
        html, body, [class*="css"] {{
            font-family: 'Manrope', sans-serif;
        }}
        [data-testid="stSidebar"] {{
            background: rgba(248, 242, 232, 0.88);
            border-right: 1px solid var(--line);
        }}
        .hero {{
            padding: 1.25rem 1.4rem 1.1rem 1.4rem;
            background: linear-gradient(135deg, rgba(15,23,42,0.96), rgba(28,36,54,0.88));
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 26px;
            color: #f8fafc;
            box-shadow: 0 20px 50px rgba(15,23,42,0.18);
            overflow: hidden;
            position: relative;
        }}
        .hero::after {{
            content: "";
            position: absolute;
            inset: auto -4rem -5rem auto;
            width: 18rem;
            height: 18rem;
            background: radial-gradient(circle, rgba(217,108,6,0.22), transparent 60%);
        }}
        .eyebrow {{
            letter-spacing: 0.16em;
            text-transform: uppercase;
            font-size: 0.75rem;
            color: rgba(248,250,252,0.68);
            margin-bottom: 0.5rem;
        }}
        .hero h1 {{
            margin: 0;
            font-size: clamp(2rem, 4vw, 3.3rem);
            line-height: 0.95;
            font-weight: 800;
        }}
        .hero p {{
            max-width: 58rem;
            color: rgba(248,250,252,0.78);
            font-size: 1rem;
            margin-top: 0.8rem;
            margin-bottom: 0;
        }}
        .metric-card {{
            padding: 1rem 1.05rem;
            border-radius: 20px;
            background: var(--card);
            border: 1px solid rgba(255,255,255,0.5);
            box-shadow: 0 16px 34px rgba(15,23,42,0.06);
            backdrop-filter: blur(8px);
            min-height: 132px;
        }}
        .metric-label {{
            color: var(--muted);
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }}
        .metric-value {{
            color: var(--ink);
            font-size: 1.75rem;
            font-weight: 800;
            line-height: 1.05;
            margin: 0.4rem 0 0.28rem 0;
        }}
        .metric-note {{
            color: var(--muted);
            font-size: 0.92rem;
        }}
        .section-title {{
            font-size: 1.15rem;
            font-weight: 800;
            color: var(--ink);
            margin-top: 0.3rem;
            margin-bottom: 0.55rem;
        }}
        .callout {{
            padding: 1rem 1.1rem;
            border-radius: 20px;
            background: rgba(255,255,255,0.72);
            border: 1px solid rgba(15,23,42,0.08);
            box-shadow: 0 14px 26px rgba(15,23,42,0.05);
        }}
        .mono {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.86rem;
        }}
        .stDataFrame, .stPlotlyChart {{
            border-radius: 18px;
            overflow: hidden;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def bar_chart(df: pd.DataFrame, x: str, y: str, color: str, title: str, orientation: str = "v") -> go.Figure:
    fig = px.bar(
        df,
        x=x if orientation == "v" else y,
        y=y if orientation == "v" else x,
        color=color,
        orientation=orientation,
        color_discrete_sequence=[ACCENT, TEAL, NAVY, ROSE, "#ca8a04", "#0891b2"],
    )
    fig.update_layout(
        title=title,
        plot_bgcolor="rgba(255,255,255,0)",
        paper_bgcolor="rgba(255,255,255,0)",
        margin=dict(l=10, r=10, t=46, b=10),
        legend_title_text="",
        font=dict(color=NAVY),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(15,23,42,0.08)")
    return fig


def build_dashboard() -> None:
    apply_theme()
    data = load_data()

    econ = prep_model_table(data["econ"], "Econometric")
    ml = prep_model_table(data["ml"], "ML")
    dl = prep_model_table(data["dl"], "Deep Learning")
    models = pd.concat([df for df in [econ, ml, dl] if isinstance(df, pd.DataFrame) and not df.empty], ignore_index=True)

    if models.empty:
        st.error("No model result tables were found in results/tables/.")
        return

    available_targets = [display_target(t) for t in models["target_norm"].dropna().unique()]
    target_choice = st.sidebar.selectbox("Primary target", available_targets, index=0)
    target_norm = {display_target(t): t for t in models["target_norm"].dropna().unique()}[target_choice]
    family_options = sorted(models["family"].dropna().unique().tolist())
    families = st.sidebar.multiselect(
        "Model families",
        family_options,
        default=family_options,
    )
    top_k = st.sidebar.slider("Leaderboard depth", min_value=5, max_value=15, value=8)

    filtered = models[(models["family"].isin(families)) & (models["target_norm"] == target_norm)].copy()
    filtered = filtered.sort_values("rmse")

    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Research Dashboard</div>
          <h1>Bitcoin, FX, and Regime-Dependent Signal</h1>
          <p>This dashboard turns the rebuilt pipeline into a decision-facing research product: what data survived audit, what the EDA changed, which model ladders actually worked, and where the project landed after econometric, ML, and DL benchmarking.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not families:
        st.write("")
        st.markdown(
            f"""
            <div class="callout">
              <div style="font-weight:800; font-size:1.05rem; color:{NAVY}; margin-bottom:0.35rem;">No model family selected</div>
              <div style="color:{SLATE}; line-height:1.7;">
                The dashboard is ready, but the sidebar filter currently excludes every model family.
                Select at least one of <span class="mono">{", ".join(family_options)}</span> to populate the leaderboard and charts.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if filtered.empty:
        st.write("")
        st.markdown(
            f"""
            <div class="callout">
              <div style="font-weight:800; font-size:1.05rem; color:{NAVY}; margin-bottom:0.35rem;">No results for this filter combination</div>
              <div style="color:{SLATE}; line-height:1.7;">
                There are no rows for <span class="mono">{target_choice}</span> under the currently selected family filter.
                Try re-enabling more model families or switching the primary target.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    leader = filtered.head(top_k)
    best = leader.iloc[0]

    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Best Current Model", str(best["model"]), f"{best['family']} on {best['feature_set']}")
    with c2:
        render_metric_card("Holdout RMSE", f"{best['rmse']:.6f}", display_target(best["target_norm"]))
    with c3:
        render_metric_card("Directional Accuracy", f"{best['da_pct']:.2f}%", "Normalized across model families")
    with c4:
        render_metric_card("Feature Set Story", str(best["feature_set"]), "Best ladder under current evidence")

    st.write("")
    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown('<div class="section-title">Model Leaderboard</div>', unsafe_allow_html=True)
        fig = px.scatter(
            leader,
            x="rmse",
            y="da_pct",
            color="family",
            size="bubble_size",
            hover_data=["model", "feature_set", "ic"],
            color_discrete_map={"Econometric": ACCENT, "ML": TEAL, "Deep Learning": ROSE},
        )
        fig.update_traces(marker=dict(line=dict(width=1, color="rgba(255,255,255,0.55)")))
        fig.update_layout(
            plot_bgcolor="rgba(255,255,255,0)",
            paper_bgcolor="rgba(255,255,255,0)",
            margin=dict(l=10, r=10, t=20, b=10),
            legend_title_text="",
            xaxis_title="RMSE (lower is better)",
            yaxis_title="Directional Accuracy (%)",
            font=dict(color=NAVY),
        )
        fig.update_traces(
            hovertemplate="<b>%{customdata[0]}</b><br>Feature set: %{customdata[1]}<br>RMSE: %{x:.6f}<br>DA: %{y:.2f}%<br>IC: %{customdata[2]:.4f}<extra></extra>"
        )
        fig.update_yaxes(gridcolor="rgba(15,23,42,0.08)")
        fig.update_xaxes(gridcolor="rgba(15,23,42,0.05)")
        st.plotly_chart(fig, use_container_width=True)

        leaderboard_table = leader[["family", "model", "feature_set", "rmse", "mae", "da_pct", "ic"]].copy()
        leaderboard_table.columns = ["Family", "Model", "Feature Set", "RMSE", "MAE", "DA %", "IC"]
        st.dataframe(leaderboard_table, use_container_width=True, hide_index=True)

    with right:
        st.markdown('<div class="section-title">Research Readout</div>', unsafe_allow_html=True)
        findings_summary = str(data["findings_summary"])
        lines = [line.strip() for line in findings_summary.splitlines() if line.strip()]
        highlights = [line for line in lines if line.startswith("Best overall for")][:4]
        bullets = "".join([f"<li>{line}</li>" for line in highlights])
        st.markdown(
            f"""
            <div class="callout">
              <div style="font-weight:800; font-size:1.05rem; color:{NAVY}; margin-bottom:0.45rem;">What The Evidence Says</div>
              <ul style="margin:0 0 0 1rem; color:{SLATE}; line-height:1.6;">
                {bullets}
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            f"""
            <div class="callout">
              <div style="font-weight:800; font-size:1.05rem; color:{NAVY}; margin-bottom:0.45rem;">Current Interpretation</div>
              <div style="color:{SLATE}; line-height:1.7;">
                Return prediction remains difficult, and gains are modest. Volatility is much easier to predict, but the strongest signal is still coming from BTC-internal structure rather than wider augmentation. Deep learning is currently a challenger, not the leading story.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    tab1, tab2, tab3, tab4 = st.tabs(["Model Stack", "EDA Signal", "Data Audit", "Project Notes"])

    with tab1:
        st.markdown('<div class="section-title">Cross-Family Benchmarking</div>', unsafe_allow_html=True)
        family_best = filtered.sort_values("rmse").groupby("family", as_index=False).first()
        family_best["label"] = family_best["model"] + " · " + family_best["feature_set"]
        fig_family = bar_chart(family_best, "label", "rmse", "family", f"Best model per family for {display_target(target_norm)}", orientation="h")
        st.plotly_chart(fig_family, use_container_width=True)

        if target_norm == "btc_return_1d":
            compare_sets = filtered.groupby("feature_set", as_index=False)["rmse"].min().sort_values("rmse")
            fig_set = px.bar(
                compare_sets,
                x="feature_set",
                y="rmse",
                color="rmse",
                color_continuous_scale=[[0, TEAL], [1, ACCENT]],
                title="Feature-set ranking for return prediction",
            )
            fig_set.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)", margin=dict(l=10, r=10, t=42, b=10), coloraxis_showscale=False)
            st.plotly_chart(fig_set, use_container_width=True)
        else:
            compare_sets = filtered.groupby("feature_set", as_index=False)["rmse"].min().sort_values("rmse")
            fig_set = px.line(
                compare_sets,
                x="feature_set",
                y="rmse",
                markers=True,
                title="Feature-set ranking for volatility prediction",
            )
            fig_set.update_traces(line=dict(color=TEAL, width=3), marker=dict(size=11, color=ACCENT))
            fig_set.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)", margin=dict(l=10, r=10, t=42, b=10))
            st.plotly_chart(fig_set, use_container_width=True)

    with tab2:
        st.markdown('<div class="section-title">EDA Signal and Structural Context</div>', unsafe_allow_html=True)
        btc_corr = data["btc_corr"]
        if isinstance(btc_corr, pd.DataFrame) and not btc_corr.empty:
            corr_df = btc_corr.rename(columns={"Unnamed: 0": "asset", "Bitcoin": "spearman_corr"}).head(12)
            fig_corr = px.bar(
                corr_df.sort_values("spearman_corr"),
                x="spearman_corr",
                y="asset",
                orientation="h",
                color="spearman_corr",
                color_continuous_scale=[[0, ROSE], [0.5, "#d4d4d8"], [1, TEAL]],
                title="BTC cross-sectional correlations from EDA",
            )
            fig_corr.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)", margin=dict(l=10, r=10, t=42, b=10), coloraxis_showscale=False)
            st.plotly_chart(fig_corr, use_container_width=True)

        cond_fx = data["conditional_fx"]
        if isinstance(cond_fx, pd.DataFrame) and not cond_fx.empty:
            top_shift = cond_fx.reindex(cond_fx["stress_minus_calm"].abs().sort_values(ascending=False).index).head(10)
            fig_shift = make_subplots(rows=1, cols=1)
            fig_shift.add_trace(go.Bar(
                x=top_shift["asset"], y=top_shift["stress_minus_calm"],
                marker_color=[ACCENT if v > 0 else TEAL for v in top_shift["stress_minus_calm"]],
                name="Stress minus calm",
            ))
            fig_shift.update_layout(
                title="FX relationships are conditional, not stable",
                plot_bgcolor="rgba(255,255,255,0)",
                paper_bgcolor="rgba(255,255,255,0)",
                margin=dict(l=10, r=10, t=42, b=10),
                yaxis_title="Correlation shift",
                xaxis_title="FX pair",
                showlegend=False,
            )
            st.plotly_chart(fig_shift, use_container_width=True)

        etf = data["etf_shift"]
        if isinstance(etf, pd.DataFrame) and not etf.empty:
            focus = etf[etf["asset"].isin(["Bitcoin", "S&P 500", "DXY", "VIX", "Gold"])].copy()
            fig_etf = go.Figure()
            for _, row in focus.iterrows():
                fig_etf.add_trace(go.Scatter(
                    x=[row["pre_std"], row["post_std"]],
                    y=[row["asset"], row["asset"]],
                    mode="lines+markers",
                    line=dict(color=SLATE, width=3),
                    marker=dict(size=11, color=[TEAL, ACCENT]),
                    showlegend=False,
                ))
            fig_etf.update_layout(
                title="ETF-era variance shifts",
                xaxis_title="Standard deviation",
                yaxis_title="",
                plot_bgcolor="rgba(255,255,255,0)",
                paper_bgcolor="rgba(255,255,255,0)",
                margin=dict(l=10, r=10, t=42, b=10),
            )
            st.plotly_chart(fig_etf, use_container_width=True)

    with tab3:
        st.markdown('<div class="section-title">Data Quality and Tail Risk</div>', unsafe_allow_html=True)
        tail = data["tail_risk"]
        if isinstance(tail, pd.DataFrame) and not tail.empty:
            focus_tail = tail.head(14).copy()
            focus_tail["tail_bubble_size"] = pd.to_numeric(focus_tail["skew"], errors="coerce").abs().clip(lower=0.05) * 18.0
            fig_tail = px.scatter(
                focus_tail,
                x="std",
                y="kurtosis",
                size="tail_bubble_size",
                color="asset",
                hover_data=["skew", "p01", "p99"],
                title="Distributional stress map",
            )
            fig_tail.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)", margin=dict(l=10, r=10, t=42, b=10), legend_title_text="")
            st.plotly_chart(fig_tail, use_container_width=True)

        dq = str(data["data_quality"])
        with st.expander("Open data quality report excerpt", expanded=False):
            st.code(dq[:3000], language="text")

    with tab4:
        st.markdown('<div class="section-title">Pipeline Narrative</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="callout">
              <div style="font-weight:800; color:{NAVY}; margin-bottom:0.35rem;">From Raw Sources To Final Story</div>
              <div style="color:{SLATE}; line-height:1.7;">
                1. Data ingestion was hardened across Yahoo, CoinMetrics, Fear & Greed, Google Trends, and macro proxies.<br>
                2. Cleaning rules were redesigned to avoid leakage and economically invalid transformations.<br>
                3. EDA changed the project thesis: FX is conditional for returns, while volatility is dominated by BTC-internal structure.<br>
                4. Feature sets were rebuilt around that evidence and benchmarked across econometric, ML, and DL families.<br>
                5. The project now supports a cleaner dissertation narrative and a stronger portfolio story.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Open EDA decision memo excerpt", expanded=False):
            st.code(str(data["eda_memo"])[:3000], language="text")
        with st.expander("Open findings summary", expanded=False):
            st.code(str(data["findings_summary"])[:3000], language="text")


if __name__ == "__main__":
    build_dashboard()
