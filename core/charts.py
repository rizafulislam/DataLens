"""Chart builders for DataLens (Plotly). One visual style for every chart."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Categorical colours, always used in this fixed order.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER = "#9a9a94"
SEQ = [[0.0, "#eef4fd"], [0.25, "#b7d3f6"], [0.5, "#5598e7"], [0.75, "#256abf"], [1.0, "#0d366b"]]
DIV = [[0.0, "#b3302f"], [0.25, "#ee9a99"], [0.5, "#efeeea"], [0.75, "#86b6ef"], [1.0, "#184f95"]]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e7e6e2"
MAX_POINTS = 20_000
MAX_SERIES = 8


def style(fig: go.Figure, title: str = "", height: int = 420, legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK), x=0, xanchor="left"),
        height=height, colorway=PALETTE,
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Segoe UI, Arial, sans-serif", size=13, color=MUTED),
        margin=dict(l=60, r=24, t=56 if title else 24, b=52),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="white", font_size=13, font_color=INK, bordercolor=GRID),
        bargap=0.12,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False, ticks="outside", tickcolor=GRID,
                     title_font=dict(color=MUTED), automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, linecolor="white", zeroline=False,
                     title_font=dict(color=MUTED), automargin=True)
    return fig


def sample(df: pd.DataFrame, n: int = MAX_POINTS) -> pd.DataFrame:
    return df.sample(n, random_state=0).sort_index() if len(df) > n else df


def thin(df: pd.DataFrame, n: int = MAX_POINTS) -> pd.DataFrame:
    """Evenly spaced rows - keeps the order, used for line plots."""
    if len(df) <= n:
        return df
    step = int(np.ceil(len(df) / n))
    return df.iloc[::step]


def fold(series: pd.Series, keep: int = MAX_SERIES - 1) -> pd.Series:
    """Keep the most common categories, group the rest as 'Other'."""
    s = series.astype("string").fillna("(missing)").astype(str)
    top = s.value_counts().index[:keep]
    if s.nunique() <= keep + 1:
        return s
    return s.where(s.isin(top), "Other")


def _color_for(levels):
    cmap, i = {}, 0
    for lv in levels:
        if lv == "Other":
            cmap[lv] = OTHER
        else:
            cmap[lv] = PALETTE[i % len(PALETTE)]
            i += 1
    return cmap


def _levels(s: pd.Series):
    order = list(s.value_counts().index)
    if "Other" in order:
        order.remove("Other")
        order.append("Other")
    return order


# --------------------------------------------------------------------------- single column
def numeric_distribution(s: pd.Series, name: str, bins: int = 50, log_y: bool = False) -> go.Figure:
    s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.2, 0.8], vertical_spacing=0.03)
    box_data = s.sample(MAX_POINTS, random_state=0) if len(s) > MAX_POINTS else s
    fig.add_trace(go.Box(x=box_data, name="", marker_color=PALETTE[0], line_width=1.5, boxpoints="outliers",
                         marker_size=4, hoverinfo="x"), row=1, col=1)
    counts, edges = np.histogram(s, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    fig.add_trace(go.Bar(x=centers, y=counts, width=np.diff(edges) * 0.96, marker_color=PALETTE[0],
                         customdata=np.c_[edges[:-1], edges[1:]],
                         hovertemplate="%{customdata[0]:.4g} to %{customdata[1]:.4g}<br>%{y:,} rows<extra></extra>"),
                  row=2, col=1)
    title = f"Distribution of {name}"
    if len(s):
        mean, med = s.mean(), s.median()
        fig.add_vline(x=mean, line_width=1.5, line_color=INK, row=2, col=1)
        fig.add_vline(x=med, line_width=1.5, line_dash="dot", line_color=INK, row=2, col=1)
        title += f"  ·  mean {mean:.4g} (solid line), median {med:.4g} (dotted line)"
    style(fig, title, 440, legend=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, row=1, col=1)
    fig.update_yaxes(title_text="Rows", type="log" if log_y else "linear", row=2, col=1)
    fig.update_xaxes(title_text=name, row=2, col=1)
    return fig


def category_counts(s: pd.Series, name: str, top: int = 20) -> go.Figure:
    vc = s.astype("string").fillna("(missing)").astype(str).value_counts()
    total = int(vc.sum())
    shown = vc.head(top)
    if len(vc) > top:
        shown = pd.concat([shown, pd.Series({f"Other ({len(vc) - top} more)": int(vc.iloc[top:].sum())})])
    shown = shown[::-1]
    labels = [str(v)[:45] for v in shown.index]
    colors = [OTHER if str(v).startswith("Other (") else PALETTE[0] for v in shown.index]
    fig = go.Figure(go.Bar(x=shown.values, y=labels, orientation="h", marker_color=colors,
                           text=[f"{100 * v / total:.1f}%" for v in shown.values], textposition="outside",
                           textfont_color=MUTED, cliponaxis=False,
                           hovertemplate="%{y}<br>%{x:,} rows<extra></extra>"))
    style(fig, f"Values of {name}", max(260, 30 * len(shown) + 110), legend=False)
    fig.update_xaxes(title_text="Rows", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False, type="category")
    return fig


def histogram_grid(df: pd.DataFrame, cols: list, ncols: int = 3, bins: int = 30) -> go.Figure | None:
    cols = cols[:30]
    if not cols:
        return None
    nrows = int(np.ceil(len(cols) / ncols))
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=[str(c)[:28] for c in cols],
                        vertical_spacing=min(0.12, 0.5 / max(nrows, 1)), horizontal_spacing=0.06)
    for i, c in enumerate(cols):
        s = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
        if s.empty:
            continue
        counts, edges = np.histogram(s, bins=bins)
        fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, width=np.diff(edges) * 0.96,
                             marker_color=PALETTE[0], hovertemplate="%{x:.4g}<br>%{y:,} rows<extra></extra>"),
                      row=i // ncols + 1, col=i % ncols + 1)
    style(fig, "", max(260, 220 * nrows), legend=False)
    fig.update_annotations(font=dict(size=12, color=INK))
    fig.update_yaxes(showticklabels=True, tickfont_size=10)
    fig.update_xaxes(tickfont_size=10)
    return fig


# --------------------------------------------------------------------------- data quality
def missing_bar(df: pd.DataFrame) -> go.Figure | None:
    miss = (df.isna().mean() * 100)
    miss = miss[miss > 0].sort_values()
    if miss.empty:
        return None
    miss = miss.tail(40)
    fig = go.Figure(go.Bar(x=miss.values, y=[str(c)[:40] for c in miss.index], orientation="h",
                           marker_color=PALETTE[0], text=[f"{v:.1f}%" for v in miss.values],
                           textposition="outside", textfont_color=MUTED, cliponaxis=False,
                           hovertemplate="%{y}<br>%{x:.2f}% missing<extra></extra>"))
    style(fig, "Missing values by column", max(240, 28 * len(miss) + 110), legend=False)
    fig.update_xaxes(title_text="% of rows missing", range=[0, max(5, min(110, miss.max() * 1.18))],
                     showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False, type="category")
    return fig


def missing_map(df: pd.DataFrame, max_rows: int = 400) -> go.Figure | None:
    cols = [c for c in df.columns if df[c].isna().any()][:60]
    if not cols:
        return None
    data = df[cols].isna()
    if len(data) > max_rows:
        size = int(np.ceil(len(data) / max_rows))
        z = data.groupby(np.arange(len(data)) // size).mean().to_numpy(dtype=float)
        ylab = "Row position (grouped)"
    else:
        z = data.to_numpy(dtype=float)
        ylab = "Row"
    fig = go.Figure(go.Heatmap(z=z, x=[str(c)[:25] for c in cols], colorscale=SEQ, zmin=0, zmax=1,
                               colorbar=dict(title="Share<br>missing", thickness=12),
                               hovertemplate="%{x}<br>block %{y}<br>%{z:.0%} missing<extra></extra>"))
    style(fig, "Where the gaps are (top = first rows)", 420, legend=False)
    fig.update_yaxes(autorange="reversed", title_text=ylab, showgrid=False)
    fig.update_xaxes(type="category")
    return fig


# --------------------------------------------------------------------------- relationships
def correlation_heatmap(corr: pd.DataFrame, title: str = "Correlation between numeric columns") -> go.Figure:
    labels = [str(c)[:22] for c in corr.columns]
    n = len(labels)
    show_text = n <= 14
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=labels, y=labels, colorscale=DIV, zmin=-1, zmax=1, xgap=2, ygap=2,
        text=np.round(corr.values, 2) if show_text else None,
        texttemplate="%{text}" if show_text else None, textfont=dict(size=11),
        colorbar=dict(title="r", thickness=12),
        hovertemplate="%{y} vs %{x}<br>r = %{z:.3f}<extra></extra>"))
    style(fig, title, int(min(900, max(380, 30 * n + 170))), legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
    fig.update_xaxes(tickangle=-40, type="category")
    return fig


def scatter(df: pd.DataFrame, x: str, y: str, color: str | None = None, trend: bool = True,
            log_x: bool = False, log_y: bool = False) -> go.Figure:
    cols = [x, y] + ([color] if color and color not in (x, y) else [])
    data = sample(df[cols].dropna(subset=[x, y]))
    fig = go.Figure()
    if color:
        groups = fold(data[color])
        cmap = _color_for(_levels(groups))
        for lv in _levels(groups):
            d = data[groups == lv]
            fig.add_trace(go.Scattergl(x=d[x], y=d[y], mode="markers", name=str(lv)[:30],
                                       marker=dict(color=cmap[lv], size=7, opacity=0.75,
                                                   line=dict(width=0.6, color="white")),
                                       hovertemplate=f"{color}: {lv}<br>{x}: %{{x:.5g}}<br>{y}: %{{y:.5g}}<extra></extra>"))
    else:
        fig.add_trace(go.Scattergl(x=data[x], y=data[y], mode="markers", name="rows",
                                   marker=dict(color=PALETTE[0], size=7, opacity=0.7,
                                               line=dict(width=0.6, color="white")),
                                   hovertemplate=f"{x}: %{{x:.5g}}<br>{y}: %{{y:.5g}}<extra></extra>"))
    title = f"{y} against {x}"
    if trend and pd.api.types.is_numeric_dtype(data[x]) and pd.api.types.is_numeric_dtype(data[y]) and len(data) > 2:
        xv, yv = data[x].astype(float).to_numpy(), data[y].astype(float).to_numpy()
        ok = np.isfinite(xv) & np.isfinite(yv)
        if ok.sum() > 2 and np.ptp(xv[ok]) > 0:
            slope, intercept = np.polyfit(xv[ok], yv[ok], 1)
            r = np.corrcoef(xv[ok], yv[ok])[0, 1]
            xs = np.array([xv[ok].min(), xv[ok].max()])
            fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name="linear fit",
                                     line=dict(color=INK, width=2, dash="dash"), hoverinfo="skip"))
            title += f"  ·  r = {r:+.3f}, R² = {r * r:.3f}"
    style(fig, title, 480, legend=True)
    fig.update_xaxes(title_text=x, type="log" if log_x else None, showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title_text=y, type="log" if log_y else None)
    return fig


def scatter_matrix(df: pd.DataFrame, cols: list, color: str | None = None) -> go.Figure:
    cols = cols[:6]
    data = sample(df[cols + ([color] if color and color not in cols else [])].dropna(subset=cols), 4000)
    dims = [dict(label=str(c)[:16], values=data[c]) for c in cols]
    fig = go.Figure()
    if color:
        groups = fold(data[color], 3)  # few colours only: every pair of groups is compared here
        cmap = _color_for(_levels(groups))
        for lv in _levels(groups):
            d = data[groups == lv]
            fig.add_trace(go.Splom(dimensions=[dict(label=str(c)[:16], values=d[c]) for c in cols], name=str(lv)[:30],
                                   marker=dict(color=cmap[lv], size=4, opacity=0.6), diagonal_visible=False,
                                   showupperhalf=False))
    else:
        fig.add_trace(go.Splom(dimensions=dims, marker=dict(color=PALETTE[0], size=4, opacity=0.5),
                               diagonal_visible=False, showupperhalf=False, name="rows"))
    style(fig, "Every pair of the chosen columns", 170 * len(cols) + 120, legend=bool(color))
    fig.update_layout(dragmode="select")
    return fig


def box_by_group(df: pd.DataFrame, value: str, group: str, violin: bool = False) -> go.Figure:
    data = df[[value, group]].dropna(subset=[value])
    groups = fold(data[group], 11)
    fig = go.Figure()
    for lv in _levels(groups):
        d = data.loc[groups == lv, value]
        d = d.sample(MAX_POINTS, random_state=0) if len(d) > MAX_POINTS else d
        col = OTHER if lv == "Other" else PALETTE[0]
        if violin:
            fig.add_trace(go.Violin(y=d, name=str(lv)[:24], line_color=col, box_visible=True,
                                    meanline_visible=True, points=False))
        else:
            fig.add_trace(go.Box(y=d, name=str(lv)[:24], marker_color=col, line_width=1.5, boxmean=True,
                                 marker_size=4))
    style(fig, f"{value} for each {group}", 460, legend=False)
    fig.update_yaxes(title_text=value)
    fig.update_xaxes(title_text=group, type="category")
    return fig


def bar_aggregate(df: pd.DataFrame, x: str, y: str | None, agg: str = "mean", color: str | None = None) -> go.Figure:
    data = df.copy()
    data["_x"] = fold(data[x], 24)
    fig = go.Figure()
    if color and color != x:
        data["_c"] = fold(data[color])
        levels = _levels(data["_c"])
        cmap = _color_for(levels)
        for lv in levels:
            d = data[data["_c"] == lv]
            g = d.groupby("_x").size() if y is None else d.groupby("_x")[y].agg(agg)
            fig.add_trace(go.Bar(x=g.index, y=g.values, name=str(lv)[:30], marker_color=cmap[lv],
                                 marker_line=dict(color="white", width=1)))
        fig.update_layout(barmode="group")
    else:
        g = data.groupby("_x").size() if y is None else data.groupby("_x")[y].agg(agg)
        g = g.sort_values(ascending=False)
        fig.add_trace(go.Bar(x=g.index, y=g.values, marker_color=PALETTE[0], name=""))
    ylab = "Rows" if y is None else f"{agg} of {y}"
    style(fig, f"{ylab} by {x}", 460, legend=bool(color and color != x))
    fig.update_xaxes(title_text=x, type="category")
    fig.update_yaxes(title_text=ylab)
    return fig


def density_heatmap(df: pd.DataFrame, x: str, y: str, bins: int = 40) -> go.Figure:
    data = df[[x, y]].dropna()
    fig = go.Figure(go.Histogram2d(x=data[x], y=data[y], nbinsx=bins, nbinsy=bins, colorscale=SEQ,
                                   colorbar=dict(title="Rows", thickness=12),
                                   hovertemplate=f"{x}: %{{x}}<br>{y}: %{{y}}<br>%{{z:,}} rows<extra></extra>"))
    style(fig, f"Where rows concentrate: {y} against {x}", 480, legend=False)
    fig.update_xaxes(title_text=x)
    fig.update_yaxes(title_text=y, showgrid=False)
    return fig


def scatter3d(df: pd.DataFrame, x: str, y: str, z: str, color: str | None = None) -> go.Figure:
    cols = list(dict.fromkeys([x, y, z] + ([color] if color else [])))
    data = sample(df[cols].dropna(subset=[x, y, z]), 8000)
    fig = go.Figure()
    if color:
        groups = fold(data[color], 3)
        cmap = _color_for(_levels(groups))
        for lv in _levels(groups):
            d = data[groups == lv]
            fig.add_trace(go.Scatter3d(x=d[x], y=d[y], z=d[z], mode="markers", name=str(lv)[:30],
                                       marker=dict(size=3, color=cmap[lv], opacity=0.8)))
    else:
        fig.add_trace(go.Scatter3d(x=data[x], y=data[y], z=data[z], mode="markers", name="rows",
                                   marker=dict(size=3, color=PALETTE[0], opacity=0.8)))
    style(fig, f"{x}, {y} and {z}", 620, legend=bool(color))
    fig.update_layout(scene=dict(xaxis_title=x, yaxis_title=y, zaxis_title=z))
    return fig


# --------------------------------------------------------------------------- trends & signals
def lines(df: pd.DataFrame, x: str | None, ys: list, separate: bool = False, rolling: int = 0,
          markers: bool = False) -> go.Figure:
    ys = ys[:MAX_SERIES]
    data = df[([x] if x else []) + ys]
    if x:
        data = data.dropna(subset=[x]).sort_values(x)
    if rolling and rolling > 1:
        data = data.copy()
        data[ys] = data[ys].rolling(int(rolling), min_periods=1, center=True).mean()
    data = thin(data)
    xv = data[x] if x else data.index
    mode = "lines+markers" if markers else "lines"
    if separate and len(ys) > 1:
        fig = make_subplots(rows=len(ys), cols=1, shared_xaxes=True, vertical_spacing=0.03)
        for i, c in enumerate(ys):
            fig.add_trace(go.Scattergl(x=xv, y=data[c], mode=mode, name=str(c), line=dict(width=2, color=PALETTE[i]),
                                       marker=dict(size=5)), row=i + 1, col=1)
            fig.update_yaxes(title_text=str(c)[:18], row=i + 1, col=1)
        style(fig, "", max(320, 190 * len(ys)), legend=False)
        fig.update_xaxes(title_text=x or "Row number", row=len(ys), col=1)
    else:
        fig = go.Figure()
        for i, c in enumerate(ys):
            fig.add_trace(go.Scattergl(x=xv, y=data[c], mode=mode, name=str(c), line=dict(width=2, color=PALETTE[i]),
                                       marker=dict(size=5)))
        style(fig, "", 460, legend=len(ys) > 1)
        fig.update_xaxes(title_text=x or "Row number")
        if len(ys) == 1:
            fig.update_yaxes(title_text=ys[0])
    fig.update_layout(hovermode="x unified")
    return fig


def spectrum_plot(freq, amp, name: str, unit: str = "Hz", log_y: bool = False) -> go.Figure:
    if len(freq) > MAX_POINTS:
        step = int(np.ceil(len(freq) / MAX_POINTS))
        n = (len(freq) // step) * step
        freq = freq[:n].reshape(-1, step)[:, 0]
        amp = amp[:n].reshape(-1, step).max(axis=1)
    fig = go.Figure(go.Scattergl(x=freq, y=amp, mode="lines", line=dict(width=1.6, color=PALETTE[0]), name=name,
                                 hovertemplate="%{x:.5g} " + unit + "<br>amplitude %{y:.4g}<extra></extra>"))
    style(fig, f"Frequency content of {name}", 400, legend=False)
    fig.update_xaxes(title_text=f"Frequency ({unit})")
    fig.update_yaxes(title_text="Amplitude", type="log" if log_y else "linear")
    return fig


def acf_plot(lags, ac, name: str, n: int) -> go.Figure:
    fig = go.Figure(go.Bar(x=lags, y=ac, marker_color=PALETTE[0], width=0.6,
                           hovertemplate="lag %{x}<br>%{y:.3f}<extra></extra>"))
    if n > 0:
        band = 1.96 / np.sqrt(n)
        for v in (band, -band):
            fig.add_hline(y=v, line_dash="dot", line_color=MUTED, line_width=1)
    style(fig, f"Autocorrelation of {name} (dotted lines: 95% noise band)", 360, legend=False)
    fig.update_xaxes(title_text="Lag (rows)")
    fig.update_yaxes(title_text="Correlation with itself", range=[min(-0.2, float(np.min(ac)) - 0.05), 1.05])
    return fig
