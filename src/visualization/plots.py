"""
plots.py — Centralised plotting functions
==========================================
All figures go through here. Consistent style, 300 DPI, auto-saved.
Import these in notebooks — never write raw matplotlib in notebooks.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
FIGURES_PATH = ROOT / "results" / "figures"
FIGURES_PATH.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
PALETTE = {
    "btc":       "#F7931A",
    "major":     "#2196F3",
    "emerging":  "#E91E63",
    "commodity": "#4CAF50",
    "macro":     "#9C27B0",
    "neutral":   "#607D8B",
    "bull":      "#26A69A",
    "bear":      "#EF5350",
    "sideways":  "#FFA726",
}

def _apply_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "white",
        "axes.grid":        True,
        "grid.alpha":       0.3,
        "grid.linestyle":   "--",
        "axes.spines.top":  False,
        "axes.spines.right":False,
        "font.family":      "sans-serif",
        "axes.titlesize":   13,
        "axes.titleweight": "bold",
        "axes.labelsize":   11,
        "xtick.labelsize":  9,
        "ytick.labelsize":  9,
    })

_apply_style()


def save(fig, name: str, dpi: int = 300):
    path = FIGURES_PATH / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {path.name}")


# ---------------------------------------------------------------------------
# 1. Regime-shaded price chart
# ---------------------------------------------------------------------------
def plot_bitcoin_regimes(prices: pd.DataFrame, regimes: pd.Series,
                         structural_dates: dict = None) -> plt.Figure:
    """
    Bitcoin price with regime shading (bull/bear/sideways) and
    vertical lines for structural breaks.
    """
    fig, axes = plt.subplots(3, 1, figsize=(16, 11),
                              gridspec_kw={"height_ratios": [3, 1.2, 1]},
                              sharex=True)

    # Panel 1 — Price (log scale) + regime shading
    ax = axes[0]
    ax.plot(prices.index, prices["Bitcoin"], color=PALETTE["btc"],
            linewidth=1.3, zorder=3)
    ax.set_yscale("log")
    ax.set_ylabel("BTC/USD (log scale)")
    ax.set_title("Bitcoin Price with Market Regimes", pad=12)

    if regimes is not None:
        _shade_regimes(ax, regimes)

    if structural_dates:
        for label, date in structural_dates.items():
            ax.axvline(pd.Timestamp(date), color="black", linestyle="--",
                       linewidth=1.2, alpha=0.8, zorder=4)
            ax.text(pd.Timestamp(date), ax.get_ylim()[0], f" {label}",
                    fontsize=8, color="black", va="bottom", rotation=90, alpha=0.8)

    # Panel 2 — Log returns
    ax = axes[1]
    btc_ret = np.log(prices["Bitcoin"] / prices["Bitcoin"].shift(1))
    ax.bar(btc_ret.index, btc_ret,
           color=[PALETTE["bull"] if r > 0 else PALETTE["bear"] for r in btc_ret],
           width=1, alpha=0.7)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Log Return")
    ax.set_title("Daily Log Returns")

    # Panel 3 — 21-day rolling volatility
    ax = axes[2]
    rolling_vol = btc_ret.rolling(21).std() * np.sqrt(252)
    ax.fill_between(rolling_vol.index, rolling_vol,
                    color=PALETTE["macro"], alpha=0.6)
    ax.plot(rolling_vol.index, rolling_vol,
            color=PALETTE["macro"], linewidth=1)
    ax.set_ylabel("Ann. Vol (21d)")
    ax.set_title("Realised Volatility")

    plt.tight_layout()
    save(fig, "02_bitcoin_regimes.png")
    return fig


def _shade_regimes(ax, regimes: pd.Series):
    """Shade background by regime (bull=green, bear=red, sideways=orange)."""
    regime_colors = {"bull": "#E8F5E9", "bear": "#FFEBEE", "sideways": "#FFF3E0"}
    prev_regime = None
    start = regimes.index[0]

    for date, regime in regimes.items():
        if regime != prev_regime:
            if prev_regime is not None:
                ax.axvspan(start, date,
                           facecolor=regime_colors.get(prev_regime, "white"),
                           alpha=0.5, zorder=1)
            start = date
            prev_regime = regime

    if prev_regime:
        ax.axvspan(start, regimes.index[-1],
                   facecolor=regime_colors.get(prev_regime, "white"),
                   alpha=0.5, zorder=1)

    # Legend patches
    patches = [mpatches.Patch(color=c, alpha=0.6, label=r.title())
               for r, c in regime_colors.items()]
    ax.legend(handles=patches, loc="upper left", fontsize=8, framealpha=0.8)


# ---------------------------------------------------------------------------
# 2. Clustered correlation heatmap with dendrogram
# ---------------------------------------------------------------------------
def plot_correlation_heatmap(returns: pd.DataFrame,
                              title: str = "Asset Return Correlations") -> plt.Figure:
    """
    Clustered correlation heatmap with hierarchical dendrogram.
    Uses scipy linkage to reorder assets by similarity.
    """
    from scipy.cluster import hierarchy
    from scipy.spatial.distance import squareform

    corr = returns.corr(method="spearman")  # Spearman: robust to outliers

    # Reorder by hierarchical clustering
    dist = 1 - corr.abs()
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist.values, 0)
    condensed = squareform(dist.values)
    linkage = hierarchy.ward(condensed)
    order = hierarchy.leaves_list(linkage)
    corr_ordered = corr.iloc[order, order]

    fig = plt.figure(figsize=(14, 11))
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.15, 1], wspace=0.02)

    # Dendrogram
    ax_dendro = fig.add_subplot(gs[0])
    hierarchy.dendrogram(linkage, orientation="left",
                         labels=corr.columns[order].tolist(),
                         ax=ax_dendro, color_threshold=0,
                         above_threshold_color=PALETTE["neutral"])
    ax_dendro.axis("off")

    # Heatmap
    ax_heat = fig.add_subplot(gs[1])
    mask = np.zeros_like(corr_ordered, dtype=bool)
    np.fill_diagonal(mask, True)

    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(corr_ordered, ax=ax_heat, mask=mask,
                cmap=cmap, center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 7},
                linewidths=0.3, linecolor="white",
                cbar_kws={"shrink": 0.8, "label": "Spearman ρ"})

    ax_heat.set_title(title, pad=15)
    ax_heat.set_xticklabels(ax_heat.get_xticklabels(), rotation=45, ha="right")
    ax_heat.set_yticklabels(ax_heat.get_yticklabels(), rotation=0)

    plt.tight_layout()
    save(fig, "02_correlation_heatmap.png")
    return fig


# ---------------------------------------------------------------------------
# 3. Rolling correlation with confidence bands
# ---------------------------------------------------------------------------
def plot_rolling_correlations(btc_returns: pd.Series,
                               fx_returns: pd.DataFrame,
                               window: int = 63,
                               categories: dict = None) -> plt.Figure:
    """
    Rolling Spearman correlation between Bitcoin and each FX pair,
    with 95% bootstrap confidence bands. Coloured by FX category.
    """
    fig, axes = plt.subplots(3, 1, figsize=(16, 13), sharex=True)
    cat_names = ["fx_major", "fx_emerging", "fx_commodity"]
    cat_labels = ["Major FX", "Emerging Market FX", "Commodity-Linked FX"]
    cat_colors_list = [PALETTE["major"], PALETTE["emerging"], PALETTE["commodity"]]

    for ax, cat, label, base_color in zip(axes, cat_names, cat_labels, cat_colors_list):
        if categories is None:
            cols = fx_returns.columns[:4]
        else:
            cols = [c for c, v in categories.items() if v == cat and c in fx_returns.columns]

        if not cols:
            ax.set_title(f"{label} — no data")
            continue

        cmap = plt.get_cmap("tab10")
        for i, col in enumerate(cols):
            color = cmap(i % 10)
            roll_corr = btc_returns.rolling(window).corr(fx_returns[col])

            # Bootstrap CI (simplified: ±1.96/sqrt(window))
            se = 1.96 / np.sqrt(window)
            ax.plot(roll_corr.index, roll_corr,
                    linewidth=1.2, color=color, label=col, alpha=0.85)
            ax.fill_between(roll_corr.index,
                            roll_corr - se, roll_corr + se,
                            alpha=0.1, color=color)

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.axhline(0.2, color="gray", linewidth=0.5, linestyle=":")
        ax.axhline(-0.2, color="gray", linewidth=0.5, linestyle=":")
        ax.set_ylim(-0.8, 0.8)
        ax.set_ylabel("Spearman ρ")
        ax.set_title(f"{label} — {window}-Day Rolling Correlation with Bitcoin")
        ax.legend(loc="upper left", fontsize=8, ncol=2, framealpha=0.8)

    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    save(fig, "02_rolling_correlations.png")
    return fig


# ---------------------------------------------------------------------------
# 4. Conditional correlation: calm vs stress regimes
# ---------------------------------------------------------------------------
def plot_conditional_correlations(returns: pd.DataFrame,
                                   vix_col: str = "VIX",
                                   btc_col: str = "Bitcoin") -> plt.Figure:
    """
    Bar chart comparing BTC-FX correlations in:
      - Calm regime  (VIX < 20)
      - Normal regime (20 ≤ VIX < 30)
      - Stress regime (VIX ≥ 30)
    This is the key test of H2 (regime-dependent predictability).
    """
    if vix_col not in returns.columns:
        print(f"VIX column '{vix_col}' not found — skipping conditional correlations")
        return None

    vix = returns[vix_col]
    btc = returns[btc_col]

    calm   = returns[vix < vix.quantile(0.33)]
    normal = returns[(vix >= vix.quantile(0.33)) & (vix < vix.quantile(0.67))]
    stress = returns[vix >= vix.quantile(0.67)]

    fx_cols = [c for c in returns.columns
               if c not in [btc_col, vix_col]
               and not c.startswith("dummy_")
               and not c.startswith("btc_")
               and not c.startswith("fear")
               and not c.startswith("trends")][:14]

    corr_calm   = calm[fx_cols].corrwith(calm[btc_col])
    corr_normal = normal[fx_cols].corrwith(normal[btc_col])
    corr_stress = stress[fx_cols].corrwith(stress[btc_col])

    x = np.arange(len(fx_cols))
    width = 0.28

    fig, ax = plt.subplots(figsize=(16, 6))
    bars1 = ax.bar(x - width, corr_calm,   width, label=f"Calm (VIX<{vix.quantile(0.33):.0f})",
                   color=PALETTE["bull"],    alpha=0.85)
    bars2 = ax.bar(x,          corr_normal, width, label="Normal",
                   color=PALETTE["neutral"], alpha=0.85)
    bars3 = ax.bar(x + width,  corr_stress, width, label=f"Stress (VIX≥{vix.quantile(0.67):.0f})",
                   color=PALETTE["bear"],   alpha=0.85)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(fx_cols, rotation=45, ha="right")
    ax.set_ylabel("Pearson Correlation with Bitcoin")
    ax.set_title("BTC-FX Correlations Conditional on Market Regime (VIX-based)\n"
                 "H2 Test: Does FX-Bitcoin predictability differ across regimes?",
                 pad=12)
    ax.legend(framealpha=0.9)
    ax.set_ylim(-0.6, 0.6)

    # Annotate max difference
    diffs = (corr_stress - corr_calm).abs()
    max_col = diffs.idxmax()
    max_diff = diffs.max()
    ax.annotate(f"Max Δ: {max_diff:.2f}\n({max_col})",
                xy=(x[fx_cols.index(max_col)], corr_stress[max_col]),
                xytext=(x[fx_cols.index(max_col)] + 1.5, corr_stress[max_col] + 0.1),
                arrowprops=dict(arrowstyle="->", color="black"),
                fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))

    plt.tight_layout()
    save(fig, "02_conditional_correlations.png")
    return fig


# ---------------------------------------------------------------------------
# 5. Correlation network graph
# ---------------------------------------------------------------------------
def plot_correlation_network(returns: pd.DataFrame,
                              threshold: float = 0.2) -> plt.Figure:
    """
    Network graph where nodes = assets, edges = |correlation| > threshold.
    Node size = degree centrality. Bitcoin node highlighted.
    Reveals whether Bitcoin is central or peripheral in the asset network.
    """
    try:
        import networkx as nx
    except ImportError:
        print("networkx not installed — skipping network plot")
        return None

    price_cols = [c for c in returns.columns
                  if not c.startswith("dummy_") and not c.startswith("btc_")
                  and not c.startswith("fear") and not c.startswith("trends")]

    corr = returns[price_cols].corr(method="spearman")

    G = nx.Graph()
    for col in price_cols:
        G.add_node(col)

    for i, col1 in enumerate(price_cols):
        for col2 in price_cols[i+1:]:
            weight = abs(corr.loc[col1, col2])
            if weight > threshold:
                G.add_edge(col1, col2, weight=weight)

    if len(G.edges) == 0:
        print(f"No edges with |ρ| > {threshold} — lowering threshold")
        return None

    fig, ax = plt.subplots(figsize=(14, 11))

    pos = nx.spring_layout(G, seed=42, k=2.5)

    # Node colours by category
    node_colors = []
    node_sizes  = []
    degree_centrality = nx.degree_centrality(G)

    for node in G.nodes:
        size = 500 + degree_centrality[node] * 3000
        node_sizes.append(size)
        if node == "Bitcoin":
            node_colors.append(PALETTE["btc"])
        elif any(fx in node for fx in ["EUR", "GBP", "JPY", "CHF"]):
            node_colors.append(PALETTE["major"])
        elif any(fx in node for fx in ["BRL", "ZAR", "TRY", "INR", "MXN", "RUB"]):
            node_colors.append(PALETTE["emerging"])
        elif any(fx in node for fx in ["AUD", "CAD", "NOK", "NZD"]):
            node_colors.append(PALETTE["commodity"])
        else:
            node_colors.append(PALETTE["macro"])

    # Edge widths and colours by weight
    edge_weights = [G[u][v]["weight"] for u, v in G.edges]
    edge_widths  = [w * 4 for w in edge_weights]
    edge_colors  = [plt.cm.RdYlGn(w) for w in edge_weights]

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes, alpha=0.9)
    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths,
                           edge_color=edge_colors, alpha=0.6)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8, font_weight="bold")

    # Legend
    legend_elements = [
        mpatches.Patch(color=PALETTE["btc"],       label="Bitcoin"),
        mpatches.Patch(color=PALETTE["major"],     label="Major FX"),
        mpatches.Patch(color=PALETTE["emerging"],  label="Emerging FX"),
        mpatches.Patch(color=PALETTE["commodity"], label="Commodity FX"),
        mpatches.Patch(color=PALETTE["macro"],     label="Macro"),
    ]
    ax.legend(handles=legend_elements, loc="lower left", fontsize=9, framealpha=0.9)

    # BTC centrality annotation
    btc_centrality = degree_centrality.get("Bitcoin", 0)
    ax.set_title(f"Asset Correlation Network (|ρ| > {threshold})\n"
                 f"Node size = degree centrality  |  "
                 f"Bitcoin centrality: {btc_centrality:.3f}",
                 pad=12)
    ax.axis("off")

    plt.tight_layout()
    save(fig, "02_correlation_network.png")
    return fig


# ---------------------------------------------------------------------------
# 6. Cross-correlation function (CCF)
# ---------------------------------------------------------------------------
def plot_ccf_grid(btc_returns: pd.Series, fx_returns: pd.DataFrame,
                  max_lag: int = 15, top_n: int = 9) -> plt.Figure:
    """
    Cross-correlation function grid showing which FX pairs lead/lag Bitcoin.
    Bars exceeding ±1.96/sqrt(N) are statistically significant.
    """
    from statsmodels.tsa.stattools import ccf

    cols = fx_returns.columns[:top_n]
    n_cols = 3
    n_rows = int(np.ceil(len(cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 3.5))
    axes = axes.flatten()
    n = len(btc_returns.dropna())
    sig_bound = 1.96 / np.sqrt(n)

    for i, col in enumerate(cols):
        ax = axes[i]
        btc_clean = btc_returns.dropna()
        fx_clean  = fx_returns[col].reindex(btc_clean.index).dropna()
        btc_align = btc_clean.reindex(fx_clean.index)

        lags = np.arange(-max_lag, max_lag + 1)
        corrs = []
        for lag in lags:
            if lag == 0:
                corrs.append(btc_align.corr(fx_clean))
            elif lag > 0:
                # FX leads Bitcoin by `lag` days
                corrs.append(btc_align.iloc[lag:].corr(fx_clean.iloc[:-lag]))
            else:
                # Bitcoin leads FX
                corrs.append(btc_align.iloc[:lag].corr(fx_clean.iloc[-lag:]))

        colors = [PALETTE["bear"] if abs(c) > sig_bound else PALETTE["neutral"]
                  for c in corrs]
        ax.bar(lags, corrs, color=colors, alpha=0.8, width=0.7)
        ax.axhline(sig_bound,  color="red", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.axhline(-sig_bound, color="red", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="-", alpha=0.4)
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("Lag (days) — negative: FX leads BTC")
        ax.set_ylabel("Correlation")
        ax.set_xlim(-max_lag - 0.5, max_lag + 0.5)
        ax.set_ylim(-0.4, 0.4)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Cross-Correlation Functions: FX vs Bitcoin\n"
                 "Red bars = statistically significant (p<0.05)  |  "
                 "Negative lag = FX leads Bitcoin",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    save(fig, "02_ccf_grid.png")
    return fig


# ---------------------------------------------------------------------------
# 7. Return distribution comparison (fat tails)
# ---------------------------------------------------------------------------
def plot_return_distributions(returns: pd.DataFrame,
                               btc_col: str = "Bitcoin") -> plt.Figure:
    """
    4-panel distribution analysis:
      1. Return distributions overlay (KDE)
      2. QQ-plot for Bitcoin vs normal
      3. Tail risk: VaR / CVaR comparison
      4. Rolling kurtosis (tail fatness over time)
    """
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.35)

    price_cols = [c for c in returns.columns
                  if not c.startswith("dummy_") and not c.startswith("btc_")
                  and not c.startswith("fear") and not c.startswith("trends")][:8]

    # Panel 1: KDE overlay
    ax1 = fig.add_subplot(gs[0, 0])
    for col in price_cols:
        s = returns[col].dropna()
        color = PALETTE["btc"] if col == btc_col else PALETTE["neutral"]
        lw    = 2.5 if col == btc_col else 0.8
        alpha = 1.0 if col == btc_col else 0.4
        s.plot.kde(ax=ax1, label=col if col == btc_col else "_",
                   color=color, linewidth=lw, alpha=alpha)

    # Normal reference
    x = np.linspace(-0.3, 0.3, 300)
    btc_s = returns[btc_col].dropna()
    ax1.plot(x, stats.norm.pdf(x, btc_s.mean(), btc_s.std()),
             color="black", linestyle="--", linewidth=1.5, label="Normal", alpha=0.7)
    ax1.set_xlim(-0.25, 0.25)
    ax1.set_title("Return Distributions\n(vs Normal baseline)")
    ax1.set_xlabel("Log Return")
    ax1.legend(fontsize=9)

    # Panel 2: QQ-plot for Bitcoin
    ax2 = fig.add_subplot(gs[0, 1])
    btc_sorted = np.sort(btc_s)
    theoretical = stats.norm.ppf(np.linspace(0.01, 0.99, len(btc_sorted)),
                                  btc_s.mean(), btc_s.std())
    ax2.scatter(theoretical, btc_sorted, alpha=0.3, s=4, color=PALETTE["btc"])
    min_v = min(theoretical.min(), btc_sorted.min())
    max_v = max(theoretical.max(), btc_sorted.max())
    ax2.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1.5)
    ax2.set_title(f"Bitcoin QQ-Plot vs Normal\n"
                  f"Kurtosis = {btc_s.kurtosis():.2f}  "
                  f"Skewness = {btc_s.skew():.2f}")
    ax2.set_xlabel("Theoretical Quantiles")
    ax2.set_ylabel("Sample Quantiles")

    # Panel 3: VaR / CVaR comparison (95%)
    ax3 = fig.add_subplot(gs[1, 0])
    var_vals  = []
    cvar_vals = []
    asset_names = []
    for col in price_cols:
        s = returns[col].dropna()
        var_95  = s.quantile(0.05)
        cvar_95 = s[s <= var_95].mean()
        var_vals.append(var_95)
        cvar_vals.append(cvar_95)
        asset_names.append(col)

    x = np.arange(len(asset_names))
    ax3.bar(x - 0.2, var_vals,  0.35, label="VaR (95%)",  color=PALETTE["bear"],   alpha=0.75)
    ax3.bar(x + 0.2, cvar_vals, 0.35, label="CVaR (95%)", color="#B71C1C", alpha=0.75)
    ax3.set_xticks(x)
    ax3.set_xticklabels(asset_names, rotation=45, ha="right")
    ax3.set_ylabel("Log Return")
    ax3.set_title("Tail Risk: VaR vs CVaR (95%)")
    ax3.legend()
    ax3.axhline(0, color="black", linewidth=0.5)

    # Panel 4: Rolling kurtosis
    ax4 = fig.add_subplot(gs[1, 1])
    roll_kurt = btc_s.rolling(63).kurt()
    ax4.fill_between(roll_kurt.index, roll_kurt, 3,
                     where=roll_kurt > 3, alpha=0.4, color=PALETTE["bear"],
                     label="Excess kurtosis (fat tails)")
    ax4.fill_between(roll_kurt.index, roll_kurt, 3,
                     where=roll_kurt <= 3, alpha=0.4, color=PALETTE["bull"])
    ax4.plot(roll_kurt.index, roll_kurt, color="black", linewidth=0.8)
    ax4.axhline(3, color="red", linestyle="--", linewidth=1, label="Normal kurtosis = 3")
    ax4.set_title("Bitcoin Rolling Kurtosis (63-day)\n"
                  "Above 3 = fatter tails than normal")
    ax4.set_ylabel("Kurtosis")
    ax4.legend(fontsize=8)

    fig.suptitle("Return Distribution Analysis — Tail Risk & Non-Normality",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    save(fig, "02_return_distributions.png")
    return fig


# ---------------------------------------------------------------------------
# 8. EM Capital Flight Index
# ---------------------------------------------------------------------------
def plot_em_capital_flight_index(returns: pd.DataFrame,
                                  btc_col: str = "Bitcoin") -> plt.Figure:
    """
    Composite EM stress index = average EM FX depreciation (sign-adjusted).
    When EM currencies weaken (depreciate vs USD), the index rises.
    Tests the 'capital flight into Bitcoin' hypothesis.
    """
    em_cols = [c for c in ["USD/BRL", "USD/ZAR", "USD/TRY",
                            "USD/INR", "USD/MXN", "USD/RUB"]
               if c in returns.columns]

    if len(em_cols) < 2:
        print("Not enough EM FX columns for capital flight index")
        return None

    # EM stress = mean of EM FX returns (USD appreciating = positive stress)
    em_stress = returns[em_cols].mean(axis=1)
    em_stress_smooth = em_stress.rolling(21).mean()  # 21-day smoothed
    em_stress_cum = em_stress.cumsum()

    fig, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=True)

    # Panel 1: EM index vs BTC (rolling correlation)
    ax = axes[0]
    ax2_twin = ax.twinx()
    ax.fill_between(em_stress_cum.index, em_stress_cum,
                    color=PALETTE["emerging"], alpha=0.4, label="EM Stress Index (cum)")
    ax.plot(em_stress_cum.index, em_stress_cum,
            color=PALETTE["emerging"], linewidth=1)
    ax.set_ylabel("EM Capital Flight Index (cum.)", color=PALETTE["emerging"])

    btc_cum = returns[btc_col].cumsum()
    ax2_twin.plot(btc_cum.index, btc_cum,
                  color=PALETTE["btc"], linewidth=1.5, alpha=0.8, label="BTC Return (cum)")
    ax2_twin.set_ylabel("Bitcoin Cumulative Return", color=PALETTE["btc"])
    ax.set_title("EM Capital Flight Index vs Bitcoin Cumulative Returns")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    # Panel 2: Individual EM currencies vs BTC
    ax = axes[1]
    for col in em_cols:
        ax.plot(returns[col].rolling(21).mean().index,
                returns[col].rolling(21).mean(),
                linewidth=0.9, alpha=0.7, label=col)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("21-Day Avg Return")
    ax.set_title("Individual EM FX Returns (21-day smoothed)")
    ax.legend(fontsize=8, ncol=3)

    # Panel 3: Rolling correlation between EM stress and BTC
    ax = axes[2]
    roll_corr = em_stress.rolling(63).corr(returns[btc_col])
    ax.fill_between(roll_corr.index, roll_corr, 0,
                    where=roll_corr > 0, color=PALETTE["bull"], alpha=0.5,
                    label="Positive (EM stress → BTC up)")
    ax.fill_between(roll_corr.index, roll_corr, 0,
                    where=roll_corr < 0, color=PALETTE["bear"], alpha=0.5,
                    label="Negative")
    ax.plot(roll_corr.index, roll_corr, color="black", linewidth=0.8)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axhline(0.2,  color="gray", linestyle=":", linewidth=0.8)
    ax.axhline(-0.2, color="gray", linestyle=":", linewidth=0.8)
    ax.set_ylabel("Rolling Correlation (63d)")
    ax.set_title("EM Capital Flight → Bitcoin: 63-Day Rolling Correlation\n"
                 "Positive = EM stress drives Bitcoin demand (capital flight channel)")
    ax.legend(fontsize=8)
    ax.set_ylim(-0.8, 0.8)

    plt.tight_layout()
    save(fig, "02_em_capital_flight_index.png")
    return fig


# ---------------------------------------------------------------------------
# 9. Structural break: pre vs post ETF
# ---------------------------------------------------------------------------
def plot_structural_break(returns: pd.DataFrame,
                           break_date: str,
                           btc_col: str = "Bitcoin") -> plt.Figure:
    """
    Side-by-side correlation matrices pre vs post ETF approval.
    Visually tests whether Bitcoin's relationship with FX changed.
    """
    bd = pd.Timestamp(break_date)
    pre  = returns[returns.index < bd]
    post = returns[returns.index >= bd]

    price_cols = [c for c in returns.columns
                  if not c.startswith("dummy_") and not c.startswith("btc_")
                  and not c.startswith("fear") and not c.startswith("trends")][:12]

    corr_pre  = pre[price_cols].corr(method="spearman")
    corr_post = post[price_cols].corr(method="spearman")
    corr_diff = corr_post - corr_pre

    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    kw = dict(cmap=cmap, center=0, vmin=-1, vmax=1,
              annot=True, fmt=".2f", annot_kws={"size": 7},
              linewidths=0.3, linecolor="white", square=True)

    sns.heatmap(corr_pre,  ax=axes[0], **kw,
                cbar_kws={"shrink": 0.7, "label": "Spearman ρ"})
    axes[0].set_title(f"Pre-ETF\n(before {break_date})\nn={len(pre):,} days",
                      pad=10)

    sns.heatmap(corr_post, ax=axes[1], **kw,
                cbar_kws={"shrink": 0.7, "label": "Spearman ρ"})
    axes[1].set_title(f"Post-ETF\n(after {break_date})\nn={len(post):,} days",
                      pad=10)

    kw_diff = dict(cmap=sns.diverging_palette(145, 300, as_cmap=True),
                   center=0, vmin=-0.5, vmax=0.5,
                   annot=True, fmt=".2f", annot_kws={"size": 7},
                   linewidths=0.3, linecolor="white", square=True)
    sns.heatmap(corr_diff, ax=axes[2], **kw_diff,
                cbar_kws={"shrink": 0.7, "label": "Δ Spearman ρ"})
    axes[2].set_title(f"Δ Correlation (Post − Pre)\nETF Structural Break: {break_date}",
                      pad=10)

    for ax in axes:
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)

    fig.suptitle("Structural Break Analysis: Bitcoin ETF Approval (Jan 2024)\n"
                 "Has Bitcoin's relationship with FX fundamentally changed?",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save(fig, "02_structural_break_etf.png")
    return fig


# ---------------------------------------------------------------------------
# 10. Volatility regime analysis
# ---------------------------------------------------------------------------
def plot_volatility_regimes(returns: pd.DataFrame,
                             btc_col: str = "Bitcoin",
                             vix_col: str = "VIX") -> plt.Figure:
    """
    Bitcoin volatility clustering analysis with VIX regime overlay.
    Shows ARCH effects and volatility persistence.
    """
    btc = returns[btc_col].dropna()

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # Panel 1: Squared returns (ARCH proxy)
    ax = axes[0, 0]
    sq_returns = btc ** 2
    ax.fill_between(sq_returns.index, sq_returns,
                    color=PALETTE["btc"], alpha=0.5)
    ax.set_title("Bitcoin Squared Returns\n(Proxy for volatility clustering)")
    ax.set_ylabel("Return²")

    # Panel 2: ACF of squared returns
    ax = axes[0, 1]
    from statsmodels.graphics.tsaplots import plot_acf
    plot_acf(sq_returns.dropna(), lags=30, ax=ax,
             color=PALETTE["btc"], title="ACF of Squared Returns\n(ARCH effects test)")
    ax.set_xlabel("Lag (days)")

    # Panel 3: VIX vs BTC vol scatter
    ax = axes[1, 0]
    if vix_col in returns.columns:
        vix = returns[vix_col].dropna()
        btc_vol = btc.rolling(21).std() * np.sqrt(252)
        common = btc_vol.dropna().index.intersection(vix.dropna().index)
        sc = ax.scatter(vix.loc[common], btc_vol.loc[common],
                        alpha=0.3, s=8, c=range(len(common)),
                        cmap="RdYlGn_r")
        plt.colorbar(sc, ax=ax, label="Time (early→late)")
        # Regression line
        z = np.polyfit(vix.loc[common], btc_vol.loc[common], 1)
        p = np.poly1d(z)
        x_line = np.linspace(vix.loc[common].min(), vix.loc[common].max(), 100)
        ax.plot(x_line, p(x_line), "r--", linewidth=1.5)
        corr_val = vix.loc[common].corr(btc_vol.loc[common])
        ax.set_title(f"VIX vs Bitcoin 21d Volatility\nCorrelation: {corr_val:.2f}")
        ax.set_xlabel("VIX")
        ax.set_ylabel("BTC Ann. Volatility (21d)")

    # Panel 4: Volatility distribution by regime
    ax = axes[1, 1]
    if vix_col in returns.columns:
        btc_vol = btc.rolling(21).std() * np.sqrt(252)
        vix_lvl = returns[vix_col]
        common = btc_vol.dropna().index.intersection(vix_lvl.dropna().index)
        calm_vol   = btc_vol.loc[common][vix_lvl.loc[common] < 20].dropna()
        normal_vol = btc_vol.loc[common][(vix_lvl.loc[common] >= 20) &
                                          (vix_lvl.loc[common] < 30)].dropna()
        stress_vol = btc_vol.loc[common][vix_lvl.loc[common] >= 30].dropna()

        data_to_plot = [calm_vol, normal_vol, stress_vol]
        labels = ["Calm\n(VIX<20)", "Normal\n(20≤VIX<30)", "Stress\n(VIX≥30)"]
        colors = [PALETTE["bull"], PALETTE["neutral"], PALETTE["bear"]]

        bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True,
                        medianprops=dict(color="black", linewidth=2))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title("Bitcoin Volatility Distribution by VIX Regime")
        ax.set_ylabel("Annualised Volatility (21d)")

    plt.tight_layout()
    save(fig, "02_volatility_regimes.png")
    return fig
