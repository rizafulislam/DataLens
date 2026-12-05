"""DataLens - drop in a data file, get the full picture.

Start it by double-clicking "Run DataLens.bat" (Windows) or:  python launch.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st

from core import analysis as an
from core import charts as ch
from core import report as rp
from core.loaders import SUPPORTED, load_file

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "sample_data", "sample_synthetic_plant.csv")
PLOT_CFG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3}}

st.set_page_config(page_title="DataLens", page_icon="📊", layout="wide")
st.markdown(
    """<style>
    .block-container{padding-top:2.2rem;max-width:1500px}
    div[data-testid="stMetric"]{border:1px solid #e7e6e2;border-radius:10px;padding:12px 14px;background:#fff}
    .dl-find{padding:9px 12px 9px 14px;margin:6px 0;border-left:4px solid #2a78d6;background:#f6f8fc;border-radius:0 6px 6px 0}
    .dl-find.warn{border-color:#eda100;background:#fdf8ec}.dl-find.good{border-color:#1baf7a;background:#eff9f5}
    </style>""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- small helpers
def show(fig, key):
    if fig is None:
        return
    try:
        st.plotly_chart(fig, width="stretch", key=key, config=PLOT_CFG)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key, config=PLOT_CFG)


def table(df, height=None, key=None):
    if df is None or len(df) == 0:
        st.caption("Nothing to show.")
        return
    try:
        view = df.style.format(precision=4, thousands=",", na_rep="") if df.size <= 20_000 else df
    except Exception:
        view = df
    kw = {"hide_index": True, "key": key}
    if height:
        kw["height"] = height
    try:
        st.dataframe(view, width="stretch", **kw)
    except TypeError:
        st.dataframe(view, use_container_width=True, **kw)


def memo(key, fn):
    """Compute once per dataset / table / column choice."""
    store = st.session_state.setdefault("memo", {})
    full = (st.session_state.get("data_key"), key)
    if full not in store:
        if len(store) > 80:
            store.clear()
        store[full] = fn()
    return store[full]


def add_dataset(name, data, source, sig=None):
    tables, notes = load_file(name, data)
    st.session_state["datasets"][name] = {"tables": tables, "notes": notes, "source": source,
                                          "size": len(data), "sig": sig}
    for stale in ("memo", "report", "excel", "csv"):  # cached results belong to the previous version of the file
        st.session_state.pop(stale, None)


def sampled_note(n_rows, limit=ch.MAX_POINTS):
    if n_rows > limit:
        st.caption(f"For speed this chart draws {limit:,} of the {n_rows:,} rows. All statistics use every row.")


# --------------------------------------------------------------------------- sidebar: files
st.session_state.setdefault("datasets", {})
datasets = st.session_state["datasets"]

with st.sidebar:
    st.title("📊 DataLens")
    st.caption("Add a data file and explore it.")
    uploads = st.file_uploader("Add data files", type=SUPPORTED, accept_multiple_files=True,
                               help="CSV, TSV, TXT, Excel, JSON, MATLAB .mat, Parquet, NumPy, HDF5")
    current = {u.name for u in uploads or []}
    for u in uploads or []:
        known = datasets.get(u.name)
        sig = (u.size, getattr(u, "file_id", None))
        if known is None or known.get("sig") != sig:
            try:
                with st.spinner(f"Reading {u.name} ..."):
                    add_dataset(u.name, u.getvalue(), "upload", sig)
            except Exception as e:
                st.error(f"**{u.name}** could not be read: {e}")
    for name in [n for n, d in datasets.items() if d["source"] == "upload" and n not in current]:
        del datasets[name]

    with st.expander("Or open by file path (good for very large files)"):
        path = st.text_input("Full path of a file", placeholder=r"D:\data\measurements.mat").strip().strip('"')
        if st.button("Open") and path:
            if not os.path.isfile(path):
                st.error("No file was found at that path.")
            else:
                try:
                    with st.spinner("Reading ..."), open(path, "rb") as fh:
                        add_dataset(os.path.basename(path), fh.read(), "path")
                except Exception as e:
                    st.error(f"Could not read the file: {e}")

    if not datasets and os.path.isfile(SAMPLE):
        if st.button("Try it with sample data"):
            with open(SAMPLE, "rb") as fh:
                add_dataset(os.path.basename(SAMPLE), fh.read(), "sample")
            st.rerun()

# --------------------------------------------------------------------------- welcome page
if not datasets:
    st.title("DataLens")
    st.subheader("Add a data file and get its complete analysis")
    st.markdown(
        "**1.** Drag a file onto **Add data files** in the left panel (or several at once).  \n"
        "**2.** Look through the tabs: overview, data quality, statistics, charts, relationships, trends.  \n"
        "**3.** Open the **Report** tab to save everything as one HTML report.\n\n"
        f"Supported files: {', '.join('.' + e for e in SUPPORTED)}"
    )
    st.info("Nothing leaves your computer. DataLens runs locally and only reads the files you give it.")
    st.stop()

# --------------------------------------------------------------------------- sidebar: pick table
with st.sidebar:
    st.divider()
    names = list(datasets.keys())
    ds_name = st.selectbox("File", names, index=len(names) - 1) if len(names) > 1 else names[0]
    ds = datasets[ds_name]
    tnames = list(ds["tables"].keys())
    if len(tnames) > 1:
        tnames = sorted(tnames, key=lambda t: -ds["tables"][t].size)
        t_name = st.selectbox("Table inside this file", tnames,
                              format_func=lambda t: f"{t}  ({len(ds['tables'][t]):,} × {ds['tables'][t].shape[1]})")
    else:
        t_name = tnames[0]
    full_df = ds["tables"][t_name]
    with st.expander("Use only some columns"):
        chosen = st.multiselect("Columns to analyse", list(full_df.columns), default=[],
                                placeholder="All columns", key=f"cols::{ds_name}::{t_name}")
    df = full_df[chosen] if chosen else full_df
    st.session_state["data_key"] = (ds_name, t_name, tuple(chosen))
    st.caption(f"{len(df):,} rows × {df.shape[1]} columns")

K = an.kinds(df)
NUM, CAT, DT = K["numeric"], K["categorical"], K["datetime"]
uid = f"{ds_name}|{t_name}|{abs(hash(tuple(chosen)))}"


def k(name):
    """Widget key tied to the current table, so choices reset cleanly when the data changes."""
    return f"{name}::{uid}"


st.title(ds_name if len(ds["tables"]) == 1 else f"{ds_name} · {t_name}")
for note in ds["notes"]:
    st.caption("ℹ️ " + note)

tabs = st.tabs(["Overview", "Data quality", "Statistics", "Distributions", "Relationships",
                "Trends & signals", "Chart builder", "Report"])

# =========================================================================== Overview
with tabs[0]:
    ov = memo("ov", lambda: an.overview(df))
    num_stats = memo("num", lambda: an.numeric_stats(df))
    corr_p = memo("corr_pearson", lambda: an.correlation(df, "pearson"))
    c = st.columns(6)
    c[0].metric("Rows", f"{ov['rows']:,}")
    c[1].metric("Columns", ov["columns"])
    c[2].metric("Numeric", ov["numeric"])
    c[3].metric("Categorical / text", ov["categorical"])
    c[4].metric("Missing cells", f"{ov['missing_pct']:.2f}%")
    c[5].metric("Duplicate rows", f"{ov['duplicates']:,}")

    st.subheader("Key findings")
    for level, text in memo("insights", lambda: an.insights(df, num_stats, corr_p)):
        st.markdown(f"<div class='dl-find {level}'>{text}</div>", unsafe_allow_html=True)

    st.subheader("Columns")
    table(memo("colsum", lambda: an.column_summary(df)), key=k("ov_cols"))
    st.subheader("The data itself")
    n_show = st.slider("Rows to show", 5, 500, 20, key=k("ov_rows"))
    where = st.radio("From", ["Start", "End", "Random"], horizontal=True, key=k("ov_where"), label_visibility="collapsed")
    part = df.head(n_show) if where == "Start" else df.tail(n_show) if where == "End" else df.sample(min(n_show, len(df)))
    try:
        st.dataframe(part, width="stretch")
    except TypeError:
        st.dataframe(part, use_container_width=True)

# =========================================================================== Data quality
with tabs[1]:
    miss_total = int(df.isna().sum().sum())
    c = st.columns(4)
    c[0].metric("Missing cells", f"{miss_total:,}")
    c[1].metric("Columns with gaps", int(df.isna().any().sum()))
    c[2].metric("Rows with any gap", f"{int(df.isna().any(axis=1).sum()):,}")
    c[3].metric("Duplicate rows", f"{ov['duplicates']:,}")
    if miss_total == 0:
        st.success("No missing values in this table.")
    else:
        a, b = st.columns(2)
        with a:
            show(ch.missing_bar(df), "q_missbar")
        with b:
            show(ch.missing_map(df), "q_missmap")
    st.subheader("Outliers in numeric columns")
    if num_stats.empty:
        st.caption("No numeric columns.")
    else:
        st.caption("Values further than 1.5 × IQR beyond the quartiles are counted as outliers.")
        out_tbl = num_stats[["Column", "Count", "Outliers", "Outliers %", "Min", "5%", "Median", "95%", "Max"]]
        table(out_tbl.sort_values("Outliers %", ascending=False), key=k("q_out"))
    st.subheader("Columns worth a second look")
    flags = []
    for col in df.columns:
        nun = an._safe_nunique(df[col])
        miss = df[col].isna().mean() * 100
        if miss >= 100:
            flags.append((col, "Completely empty"))
        elif nun <= 1:
            flags.append((col, "Only one value - carries no information"))
        elif miss >= 50:
            flags.append((col, f"{miss:.0f}% missing"))
        elif col in CAT and nun > 50 and nun >= 0.9 * df[col].notna().sum():
            flags.append((col, "Almost every value is unique - ID or free text"))
        elif col in CAT and nun > 50:
            flags.append((col, f"{nun:,} different values - very high for a category"))
    if flags:
        table(pd.DataFrame(flags, columns=["Column", "Why"]), key=k("q_flags"))
    else:
        st.success("Nothing unusual found.")
    if ov["duplicates"]:
        with st.expander(f"Show the {ov['duplicates']:,} duplicate rows"):
            try:
                dup = df[df.duplicated(keep=False)]
            except TypeError:
                dup = df[df.astype(str).duplicated(keep=False)]
            st.dataframe(dup.head(1000))

# =========================================================================== Statistics
with tabs[2]:
    st.subheader("Numeric columns")
    if num_stats.empty:
        st.caption("No numeric columns.")
    else:
        table(num_stats, key=k("s_num"))
        st.caption("Skewness: 0 is symmetric, beyond ±1 is clearly lopsided. Kurtosis: above 0 means heavier tails than a "
                   "normal distribution. CV % is standard deviation as a percentage of the mean. "
                   "Normality p (D'Agostino-Pearson test): above 0.05 is consistent with a normal distribution.")
    st.subheader("Categorical / text columns")
    table(memo("cat", lambda: an.categorical_stats(df)), key=k("s_cat"))
    if DT:
        st.subheader("Date / time columns")
        table(memo("dts", lambda: an.datetime_stats(df).astype(str)), key=k("s_dt"))
    groups = an.group_candidates(df)
    if NUM and groups:
        st.subheader("Compare groups")
        a, b = st.columns(2)
        g_val = a.selectbox("Number to compare", NUM, key=k("s_gval"))
        g_by = b.selectbox("Split by", [g for g in groups if g != g_val] or groups, key=k("s_gby"))
        if g_val != g_by:
            res = an.group_test(df, g_val, g_by)
            table(res["table"], key=k("s_gtbl"))
            if np.isfinite(res["anova_p"]) or np.isfinite(res["kruskal_p"]):
                p = res["kruskal_p"] if np.isfinite(res["kruskal_p"]) else res["anova_p"]
                verdict = ("The groups differ by more than chance would explain." if p < 0.05
                           else "The differences between groups are within what chance alone could produce.")
                st.markdown(f"**{verdict}**  ANOVA p = {res['anova_p']:.4g} · Kruskal-Wallis p = {res['kruskal_p']:.4g} "
                            "(below 0.05 is the usual threshold).")

# =========================================================================== Distributions
with tabs[3]:
    if not len(df.columns):
        st.caption("No columns.")
    else:
        mode = st.radio("View", ["One column in detail", "All numeric columns at once"], horizontal=True, key=k("d_mode"))
        if mode == "One column in detail":
            col = st.selectbox("Column", list(df.columns), key=k("d_col"))
            if col in NUM:
                a, b = st.columns([3, 1])
                bins = b.slider("Bars", 10, 200, 50, key=k("d_bins"))
                logy = b.checkbox("Log scale for counts", key=k("d_log"))
                with a:
                    show(ch.numeric_distribution(df[col], col, bins, logy), "d_hist")
                row = num_stats[num_stats["Column"] == col]
                if len(row):
                    r = row.iloc[0]
                    b.metric("Mean", f"{r['Mean']:.4g}")
                    b.metric("Median", f"{r['Median']:.4g}")
                    b.metric("Std", f"{r['Std']:.4g}")
                    b.metric("Outliers", f"{int(r['Outliers']):,}")
            elif col in DT:
                s = df[col].dropna()
                counts = s.dt.floor("D").value_counts().sort_index() if len(s) else pd.Series(dtype=int)
                if len(counts) > 400:
                    counts = s.dt.to_period("M").dt.to_timestamp().value_counts().sort_index()
                fig = ch.go.Figure(ch.go.Bar(x=counts.index, y=counts.values, marker_color=ch.PALETTE[0]))
                show(ch.style(fig, f"Rows over time ({col})", 400, legend=False), "d_dt")
            else:
                top = st.slider("Values to show", 5, 50, 20, key=k("d_top"))
                show(ch.category_counts(df[col], col, top), "d_cat")
        else:
            if not NUM:
                st.caption("No numeric columns.")
            else:
                per_row = st.slider("Charts per row", 2, 5, 3, key=k("d_per"))
                show(ch.histogram_grid(df, NUM, per_row), "d_grid")
                if len(NUM) > 30:
                    st.caption("Showing the first 30 numeric columns. Use 'Use only some columns' in the sidebar to pick others.")

# =========================================================================== Relationships
with tabs[4]:
    if len(NUM) < 2:
        st.info("At least two numeric columns are needed to study relationships.")
    else:
        method = st.radio("Correlation type", ["pearson", "spearman"], horizontal=True, key=k("r_method"),
                          format_func=lambda m: {"pearson": "Pearson (straight-line)", "spearman": "Spearman (rank-based, any steady trend)"}[m])
        corr = memo(f"corr_{method}", lambda: an.correlation(df, method))
        if corr.empty:
            st.caption("The numeric columns do not vary enough to correlate.")
        else:
            a, b = st.columns([3, 2])
            with a:
                show(ch.correlation_heatmap(corr), "r_heat")
            with b:
                st.markdown("**Strongest pairs**")
                table(an.top_pairs(corr, 15), height=460, key=k("r_pairs"))
            if len(NUM) > 60:
                st.caption("Correlations use the first 60 numeric columns.")
        st.subheader("Look at one pair")
        pairs = an.top_pairs(corr, 1) if not corr.empty else pd.DataFrame()
        dx = NUM.index(pairs.iloc[0]["Column A"]) if len(pairs) else 0
        dy = NUM.index(pairs.iloc[0]["Column B"]) if len(pairs) else 1
        a, b, c3 = st.columns(3)
        sx = a.selectbox("Horizontal", NUM, index=dx, key=f"r_x::{uid}")
        sy = b.selectbox("Vertical", NUM, index=dy, key=f"r_y::{uid}")
        groups = an.group_candidates(df)
        sc = c3.selectbox("Colour by", ["(none)"] + groups, key=k("r_c"))
        show(ch.scatter(df, sx, sy, None if sc == "(none)" else sc), "r_scatter")
        sampled_note(len(df))
        st.subheader("Several columns at once")
        default = list(corr.abs().sum().sort_values(ascending=False).index[:4]) if not corr.empty else NUM[:4]
        mcols = st.multiselect("Columns (up to 6)", NUM, default=default, max_selections=6, key=f"r_m::{uid}")
        if len(mcols) >= 2:
            show(ch.scatter_matrix(df, mcols, None if sc == "(none)" else sc), "r_matrix")
            if sc != "(none)" and df[sc].nunique() > 4:
                st.caption("Only the three most common groups keep their own colour here; the rest are grey.")

# =========================================================================== Trends & signals
with tabs[5]:
    if not NUM:
        st.info("At least one numeric column is needed.")
    else:
        st.caption("Plots values in row order or against a time column - for measurements, signals and time series.")
        a, b = st.columns([1, 3])
        x_opts = ["Row number"] + DT + NUM
        x_default = 1 if DT else 0
        if not DT:
            import re as _re
            for cand in NUM:
                if _re.search(r"(^t$|time|sec|timestamp|^ts$)", str(cand).lower()):
                    vals = df[cand].dropna()
                    if len(vals) > 2 and vals.is_monotonic_increasing and vals.is_unique:
                        x_default = x_opts.index(cand)
                        break
        tx = a.selectbox("Horizontal axis", x_opts, index=x_default, key=f"t_x::{uid}")
        y_opts = [c for c in NUM if c != tx]
        ty = b.multiselect("Columns to plot (up to 8)", y_opts, default=y_opts[:min(3, len(y_opts))],
                           max_selections=8, key=f"t_y::{uid}")
        a, b, c3 = st.columns(3)
        sep = a.checkbox("One panel per column (best when their scales differ)", value=True, key=k("t_sep"))
        marks = b.checkbox("Show points", key=k("t_mark"))
        roll = c3.number_input("Smoothing: moving-average window in rows (0 = off)", 0, 100000, 0, key=k("t_roll"))
        xcol = None if tx == "Row number" else tx
        if ty:
            show(ch.lines(df, xcol, ty, sep, int(roll), marks), "t_lines")
            sampled_note(len(df))

            st.subheader("Frequency content (FFT)")
            fs_default, unit = 1.0, "cycles per row"
            if xcol is not None:
                xs = df[xcol].dropna().sort_values()
                if xcol in DT:
                    step = xs.diff().dt.total_seconds().median()
                else:
                    step = xs.astype(float).diff().median()
                if step and np.isfinite(step) and step > 0:
                    fs_default, unit = float(1.0 / step), ("Hz" if xcol in DT else f"cycles per unit of {xcol}")
            a, b, c3 = st.columns(3)
            fcol = a.selectbox("Column", ty, key=k("t_fcol"))
            fs = b.number_input("Sampling rate (samples per second, if you know it)", min_value=1e-9,
                                value=float(fs_default), format="%.6g", key=f"t_fs::{uid}::{tx}")
            flog = c3.checkbox("Log scale for amplitude", key=k("t_flog"))
            if fs != 1.0 and unit == "cycles per row":
                unit = "Hz"
            series = df.sort_values(xcol)[fcol] if xcol else df[fcol]
            freq, amp = an.spectrum(series, fs)
            if len(freq):
                a, b = st.columns([3, 1])
                with a:
                    show(ch.spectrum_plot(freq, amp, fcol, unit, flog), "t_fft")
                with b:
                    st.markdown("**Strongest frequencies**")
                    dom = an.dominant_frequencies(freq, amp)
                    dom["Period"] = 1.0 / dom["Frequency"]
                    table(dom, key=k("t_dom"))
                st.caption("Mean removed and a Hann window applied before the FFT. Assumes evenly spaced samples; "
                           "missing values are skipped.")
                lags, ac = an.autocorrelation(series, 200)
                if len(lags):
                    show(ch.acf_plot(lags[1:], ac[1:], fcol, int(series.notna().sum())), "t_acf")
                    st.caption("Bars outside the dotted band mean the column repeats or drifts in a way noise would not.")
            else:
                st.caption("Not enough values for a spectrum.")

# =========================================================================== Chart builder
with tabs[6]:
    kinds_list = ["Scatter", "Line", "Bar", "Histogram", "Box", "Violin", "Density heatmap", "3-D scatter"]
    a, b = st.columns([1, 3])
    with a:
        kind = st.selectbox("Chart type", kinds_list, key=k("c_kind"))
        allc = list(df.columns)
        groups = an.group_candidates(df, 50)
        fig = None
        if kind in ("Scatter", "Density heatmap") and len(NUM) >= 2:
            cx = st.selectbox("Horizontal", NUM, key=k("c_x"))
            cy = st.selectbox("Vertical", NUM, index=1, key=k("c_y"))
            if kind == "Scatter":
                cc = st.selectbox("Colour by", ["(none)"] + groups, key=k("c_c"))
                tr = st.checkbox("Linear fit", True, key=k("c_tr"))
                lx = st.checkbox("Log horizontal axis", key=k("c_lx"))
                ly = st.checkbox("Log vertical axis", key=k("c_ly"))
                fig = ch.scatter(df, cx, cy, None if cc == "(none)" else cc, tr, lx, ly)
            else:
                nb = st.slider("Grid size", 10, 100, 40, key=k("c_nb"))
                fig = ch.density_heatmap(df, cx, cy, nb)
        elif kind == "Line" and NUM:
            cx = st.selectbox("Horizontal", ["Row number"] + DT + NUM, key=k("c_lx2"))
            cys = st.multiselect("Vertical (up to 8)", [c for c in NUM if c != cx], default=[c for c in NUM if c != cx][:1],
                                 max_selections=8, key=k("c_ly2"))
            sp = st.checkbox("One panel per column", key=k("c_sp"))
            if cys:
                fig = ch.lines(df, None if cx == "Row number" else cx, cys, sp)
        elif kind == "Bar" and (CAT or groups):
            cx = st.selectbox("Categories", list(dict.fromkeys(CAT + groups)), key=k("c_bx"))
            cy = st.selectbox("Bar height", ["Number of rows"] + NUM, key=k("c_by"))
            agg = st.selectbox("Summarise with", ["mean", "sum", "median", "min", "max", "std"], key=k("c_agg"),
                               disabled=cy == "Number of rows")
            cc = st.selectbox("Split bars by", ["(none)"] + [g for g in groups if g != cx], key=k("c_bc"))
            fig = ch.bar_aggregate(df, cx, None if cy == "Number of rows" else cy, agg, None if cc == "(none)" else cc)
        elif kind == "Histogram" and NUM:
            cx = st.selectbox("Column", NUM, key=k("c_hx"))
            nb = st.slider("Bars", 10, 200, 50, key=k("c_hb"))
            ly = st.checkbox("Log scale for counts", key=k("c_hl"))
            fig = ch.numeric_distribution(df[cx], cx, nb, ly)
        elif kind in ("Box", "Violin") and NUM:
            cy = st.selectbox("Number", NUM, key=k("c_vy"))
            if groups:
                cx = st.selectbox("Split by", [g for g in groups if g != cy] or groups, key=k("c_vx"))
                fig = ch.box_by_group(df, cy, cx, violin=(kind == "Violin"))
            else:
                tmp = df[[cy]].assign(all="all rows")
                fig = ch.box_by_group(tmp, cy, "all", violin=(kind == "Violin"))
        elif kind == "3-D scatter" and len(NUM) >= 3:
            cx = st.selectbox("X", NUM, index=0, key=k("c_3x"))
            cy = st.selectbox("Y", NUM, index=1, key=k("c_3y"))
            cz = st.selectbox("Z", NUM, index=2, key=k("c_3z"))
            cc = st.selectbox("Colour by", ["(none)"] + groups, key=k("c_3c"))
            fig = ch.scatter3d(df, cx, cy, cz, None if cc == "(none)" else cc)
    with b:
        if fig is None:
            st.info("This chart type needs columns this table does not have (or none are selected yet).")
        else:
            show(fig, "c_fig")
            st.caption("Hover a chart for exact values. The camera icon at its top right saves it as a PNG image.")

# =========================================================================== Report
with tabs[7]:
    st.subheader("Save the whole analysis")
    st.write("The report is a single HTML file: findings, column list, statistics tables, distributions and "
             "correlations. Charts in it stay interactive, it opens in any browser, works offline, and can be "
             "printed to PDF from the browser (Ctrl+P).")
    base = os.path.splitext(ds_name)[0] + ("" if len(ds["tables"]) == 1 else f"_{t_name}")
    base = "".join(ch_ if ch_.isalnum() or ch_ in "-_ " else "_" for ch_ in base)
    rkey = ("report", st.session_state["data_key"])
    if st.button("Build report", type="primary"):
        with st.spinner("Building the report ..."):
            st.session_state["report"] = (rkey, rp.build_html(df, base))
    built = st.session_state.get("report")
    if built and built[0] == rkey:
        st.download_button("⬇ Download report (HTML)", built[1].encode("utf-8"), f"{base}_report.html", "text/html")
    st.divider()
    a, b = st.columns(2)
    with a:
        st.markdown("**Statistics as an Excel workbook**")
        if st.button("Prepare Excel file"):
            st.session_state["excel"] = (rkey, rp.build_excel(df))
        xl = st.session_state.get("excel")
        if xl and xl[0] == rkey:
            st.download_button("⬇ Download statistics (.xlsx)", xl[1], f"{base}_statistics.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with b:
        st.markdown("**This table as CSV**")
        st.caption("Handy for .mat or JSON files you want in spreadsheet form.")
        if st.button("Prepare CSV file"):
            st.session_state["csv"] = (rkey, df.to_csv(index=False).encode("utf-8-sig"))
        cs = st.session_state.get("csv")
        if cs and cs[0] == rkey:
            st.download_button("⬇ Download table (.csv)", cs[1], f"{base}.csv", "text/csv")
