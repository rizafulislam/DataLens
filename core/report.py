"""Builds the full stand-alone HTML report and the Excel statistics workbook."""
from __future__ import annotations

import html
import io
from datetime import datetime

import pandas as pd

from . import analysis as an
from . import charts as ch

CSS = """
body{font-family:'Segoe UI',Arial,sans-serif;color:#0b0b0b;background:#fff;margin:0}
main{max-width:1100px;margin:0 auto;padding:32px 28px 60px}
h1{font-size:28px;margin:0 0 4px} h2{font-size:20px;margin:44px 0 12px;padding-top:16px;border-top:1px solid #e7e6e2}
h3{font-size:15px;margin:22px 0 8px;color:#52514e}
.sub{color:#52514e;margin:0 0 24px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:18px 0}
.tile{border:1px solid #e7e6e2;border-radius:10px;padding:14px 16px}
.tile b{display:block;font-size:24px} .tile span{color:#52514e;font-size:13px}
ul.find{list-style:none;padding:0;margin:0} ul.find li{padding:9px 12px 9px 14px;margin:6px 0;border-left:4px solid #2a78d6;background:#f6f8fc;border-radius:0 6px 6px 0}
ul.find li.warn{border-color:#eda100;background:#fdf8ec} ul.find li.good{border-color:#1baf7a;background:#eff9f5}
.scroll{overflow-x:auto;border:1px solid #e7e6e2;border-radius:8px}
table{border-collapse:collapse;font-size:12.5px;width:100%}
th{background:#f4f4f1;text-align:left;position:sticky;top:0} th,td{padding:6px 10px;border-bottom:1px solid #eeede9;white-space:nowrap}
td{font-variant-numeric:tabular-nums}
.note{color:#52514e;font-size:13px}
"""


def _fmt(v):
    if isinstance(v, float):
        if pd.isna(v):
            return ""
        return f"{v:,.4g}" if abs(v) < 1e6 and (abs(v) >= 1e-3 or v == 0) else f"{v:.3e}"
    return html.escape(str(v))


def _table(df: pd.DataFrame, max_rows: int = 200) -> str:
    if df is None or df.empty:
        return "<p class='note'>Nothing to show.</p>"
    df = df.head(max_rows)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{_fmt(v)}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False, name=None))
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def build_html(df: pd.DataFrame, title: str) -> str:
    """Return one self-contained HTML page (charts stay interactive, works offline)."""
    k = an.kinds(df)
    ov = an.overview(df)
    num = an.numeric_stats(df)
    cat = an.categorical_stats(df)
    dts = an.datetime_stats(df)
    corr = an.correlation(df)
    spear = an.correlation(df, "spearman")
    findings = an.insights(df, num, corr)

    first = [True]

    def fig_html(fig):
        if fig is None:
            return ""
        out = fig.to_html(full_html=False, include_plotlyjs=True if first[0] else False,
                          config={"displaylogo": False})
        first[0] = False
        return out

    p = []
    p.append(f"<h1>{html.escape(title)}</h1>")
    p.append(f"<p class='sub'>Data analysis report · generated {datetime.now():%d %B %Y, %H:%M} by DataLens</p>")
    tiles = [("Rows", f"{ov['rows']:,}"), ("Columns", ov["columns"]), ("Numeric", ov["numeric"]),
             ("Categorical / text", ov["categorical"]), ("Date / time", ov["datetime"]),
             ("Missing cells", f"{ov['missing_pct']:.2f}%"), ("Duplicate rows", f"{ov['duplicates']:,}"),
             ("Size in memory", f"{ov['memory_mb']:.1f} MB")]
    p.append("<div class='tiles'>" + "".join(f"<div class='tile'><b>{v}</b><span>{n}</span></div>" for n, v in tiles) + "</div>")

    p.append("<h2>1. Key findings</h2><ul class='find'>" +
             "".join(f"<li class='{lv}'>{html.escape(t)}</li>" for lv, t in findings) + "</ul>")

    p.append("<h2>2. Columns</h2>" + _table(an.column_summary(df), 500))
    p.append("<h3>First 10 rows</h3>" + _table(df.head(10).astype(str)))

    p.append("<h2>3. Data quality</h2>")
    mb = ch.missing_bar(df)
    if mb is None:
        p.append("<p class='note'>There are no missing values.</p>")
    else:
        p.append(fig_html(mb) + fig_html(ch.missing_map(df)))

    p.append("<h2>4. Statistics</h2>")
    if not num.empty:
        p.append("<h3>Numeric columns</h3>" + _table(num, 500))
        p.append("<p class='note'>Outliers use the 1.5×IQR rule. Normality p comes from the D'Agostino-Pearson test "
                 "(on at most 5,000 sampled rows); p above 0.05 means the column is consistent with a normal distribution. "
                 "CV % is the standard deviation as a percentage of the mean.</p>")
    if not cat.empty:
        p.append("<h3>Categorical / text columns</h3>" + _table(cat, 500))
    if not dts.empty:
        p.append("<h3>Date / time columns</h3>" + _table(dts.astype(str), 100))

    p.append("<h2>5. Distributions</h2>")
    if k["numeric"]:
        p.append(fig_html(ch.histogram_grid(df, k["numeric"])))
        if len(k["numeric"]) > 30:
            p.append("<p class='note'>Showing the first 30 numeric columns.</p>")
    for c in [c for c in k["categorical"] if 1 < df[c].nunique(dropna=True) <= 50][:12]:
        p.append(fig_html(ch.category_counts(df[c], c, 15)))

    p.append("<h2>6. Relationships</h2>")
    if corr.empty:
        p.append("<p class='note'>At least two numeric columns are needed for correlations.</p>")
    else:
        p.append(fig_html(ch.correlation_heatmap(corr, "Pearson correlation (straight-line relationship)")))
        p.append("<h3>Strongest pairs (Pearson)</h3>" + _table(an.top_pairs(corr, 20)))
        if not spear.empty:
            p.append("<h3>Strongest pairs (Spearman, rank-based)</h3>" + _table(an.top_pairs(spear, 20)))
        best = an.top_pairs(corr, 3)
        for _, r in best.iterrows():
            p.append(fig_html(ch.scatter(df, r["Column A"], r["Column B"])))

    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<title>{html.escape(title)} - DataLens report</title><style>{CSS}</style></head>"
            f"<body><main>{''.join(p)}</main></body></html>")


def build_excel(df: pd.DataFrame) -> bytes:
    """Statistics tables as one Excel workbook."""
    corr = an.correlation(df)
    sheets = {
        "Columns": an.column_summary(df),
        "Numeric stats": an.numeric_stats(df),
        "Categorical stats": an.categorical_stats(df),
        "Date stats": an.datetime_stats(df).astype(str),
        "Top correlations": an.top_pairs(corr, 200),
    }
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, table in sheets.items():
            if table is not None and not table.empty:
                table.to_excel(xw, sheet_name=name, index=False)
        if not corr.empty:
            corr.to_excel(xw, sheet_name="Correlation matrix")
        pd.DataFrame(an.insights(df), columns=["Level", "Finding"]).to_excel(xw, sheet_name="Findings", index=False)
    return buf.getvalue()
