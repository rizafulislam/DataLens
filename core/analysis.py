"""Statistics and automatic findings for DataLens."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps


# --------------------------------------------------------------------------- column kinds
def kinds(df: pd.DataFrame) -> dict:
    """Split columns into numeric / datetime / categorical."""
    out = {"numeric": [], "datetime": [], "categorical": []}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            out["datetime"].append(c)
        elif pd.api.types.is_bool_dtype(s):
            out["categorical"].append(c)
        elif pd.api.types.is_numeric_dtype(s):
            out["numeric"].append(c)
        else:
            out["categorical"].append(c)
    return out


def group_candidates(df: pd.DataFrame, max_levels: int = 20) -> list:
    """Columns that make sense for grouping / colouring."""
    k = kinds(df)
    out = [c for c in k["categorical"] if 1 < df[c].nunique(dropna=True) <= max_levels]
    out += [c for c in k["numeric"] if 1 < df[c].nunique(dropna=True) <= min(max_levels, 12)]
    return out


def _safe_nunique(s: pd.Series) -> int:
    try:
        return int(s.nunique(dropna=True))
    except TypeError:
        return int(s.astype(str).nunique(dropna=True))


def duplicate_rows(df: pd.DataFrame) -> int:
    try:
        return int(df.duplicated().sum())
    except TypeError:
        return int(df.astype(str).duplicated().sum())


# --------------------------------------------------------------------------- summaries
def overview(df: pd.DataFrame) -> dict:
    k = kinds(df)
    cells = df.shape[0] * df.shape[1]
    missing = int(df.isna().sum().sum())
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric": len(k["numeric"]),
        "categorical": len(k["categorical"]),
        "datetime": len(k["datetime"]),
        "missing_cells": missing,
        "missing_pct": 100 * missing / cells if cells else 0.0,
        "duplicates": duplicate_rows(df),
        "memory_mb": float(df.memory_usage(deep=True).sum() / 1e6),
    }


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    k = kinds(df)
    kind_of = {c: name for name, cols in k.items() for c in cols}
    rows = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        miss = int(s.isna().sum())
        nonnull = s.dropna()
        rows.append({
            "Column": c,
            "Kind": kind_of[c],
            "Data type": str(s.dtype),
            "Filled": n - miss,
            "Missing": miss,
            "Missing %": round(100 * miss / n, 2) if n else 0.0,
            "Unique": _safe_nunique(s),
            "Example": str(nonnull.iloc[0])[:40] if len(nonnull) else "",
        })
    return pd.DataFrame(rows)


def iqr_outliers(s: pd.Series) -> int:
    s = s.dropna()
    if len(s) < 8:
        return 0
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())


def numeric_stats(df: pd.DataFrame) -> pd.DataFrame:
    cols = kinds(df)["numeric"]
    rows = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce").astype(float)
        s = s.replace([np.inf, -np.inf], np.nan).dropna()
        if s.empty:
            continue
        q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        mean, std = s.mean(), s.std()
        p_norm = np.nan
        if len(s) >= 20 and std > 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    sample = s.sample(5000, random_state=0) if len(s) > 5000 else s
                    p_norm = float(sps.normaltest(sample).pvalue)
                except Exception:
                    pass
        out = iqr_outliers(s)
        rows.append({
            "Column": c, "Count": int(len(s)), "Mean": mean, "Std": std, "Min": s.min(),
            "5%": q[0.05], "25%": q[0.25], "Median": q[0.5], "75%": q[0.75], "95%": q[0.95], "Max": s.max(),
            "Range": s.max() - s.min(), "IQR": q[0.75] - q[0.25],
            "Skewness": float(s.skew()) if len(s) > 2 else np.nan,
            "Kurtosis": float(s.kurt()) if len(s) > 3 else np.nan,
            "CV %": abs(100 * std / mean) if mean not in (0, np.nan) and np.isfinite(mean) and mean != 0 else np.nan,
            "Zeros": int((s == 0).sum()),
            "Outliers": out,
            "Outliers %": round(100 * out / len(s), 2),
            "Normality p": p_norm,
        })
    return pd.DataFrame(rows)


def categorical_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in kinds(df)["categorical"]:
        s = df[c].dropna().astype(str)
        if s.empty:
            continue
        vc = s.value_counts()
        rows.append({
            "Column": c, "Count": int(len(s)), "Unique": int(len(vc)),
            "Most common": str(vc.index[0])[:50], "Its count": int(vc.iloc[0]),
            "Its share %": round(100 * vc.iloc[0] / len(s), 2),
            "Least common": str(vc.index[-1])[:50], "Its count ": int(vc.iloc[-1]),
        })
    return pd.DataFrame(rows)


def datetime_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in kinds(df)["datetime"]:
        s = df[c].dropna()
        if s.empty:
            continue
        step = s.sort_values().diff().dropna()
        rows.append({
            "Column": c, "Count": int(len(s)), "Start": s.min(), "End": s.max(),
            "Span": str(s.max() - s.min()),
            "Typical step": str(step.median()) if len(step) else "",
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- relationships
def correlation(df: pd.DataFrame, method: str = "pearson", max_cols: int = 60) -> pd.DataFrame:
    cols = [c for c in kinds(df)["numeric"] if df[c].nunique(dropna=True) > 1][:max_cols]
    if len(cols) < 2:
        return pd.DataFrame()
    data = df[cols]
    if len(data) > 200_000:
        data = data.sample(200_000, random_state=0)
    return data.astype(float).corr(method=method)


def top_pairs(corr: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    if corr.empty:
        return pd.DataFrame(columns=["Column A", "Column B", "Correlation"])
    rows = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = corr.iloc[i, j]
            if np.isfinite(v):
                rows.append((cols[i], cols[j], float(v)))
    out = pd.DataFrame(rows, columns=["Column A", "Column B", "Correlation"])
    if out.empty:
        return out
    out["Strength"] = out["Correlation"].abs().map(
        lambda a: "very strong" if a >= 0.9 else "strong" if a >= 0.7 else "moderate" if a >= 0.4 else "weak")
    return out.reindex(out["Correlation"].abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)


def group_test(df: pd.DataFrame, value: str, group: str) -> dict:
    """Compare a numeric column across groups: summary table + ANOVA and Kruskal-Wallis."""
    data = df[[value, group]].dropna()
    data[group] = data[group].astype(str)
    table = data.groupby(group)[value].agg(["count", "mean", "std", "min", "median", "max"]).reset_index()
    table.columns = ["Group", "Count", "Mean", "Std", "Min", "Median", "Max"]
    samples = [g[value].astype(float).values for _, g in data.groupby(group) if len(g) >= 2]
    res = {"table": table, "anova_p": np.nan, "kruskal_p": np.nan}
    if len(samples) >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res["anova_p"] = float(sps.f_oneway(*samples).pvalue)
            except Exception:
                pass
            try:
                res["kruskal_p"] = float(sps.kruskal(*samples).pvalue)
            except Exception:
                pass
    return res


# --------------------------------------------------------------------------- signal helpers
def spectrum(values, fs: float = 1.0, max_points: int = 1_000_000):
    """Single-sided amplitude spectrum (mean removed, Hann window)."""
    x = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)[:max_points]
    n = len(x)
    if n < 8:
        return np.array([]), np.array([])
    x = x - x.mean()
    w = np.hanning(n)
    amp = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
    freq = np.fft.rfftfreq(n, d=1.0 / fs)
    return freq[1:], amp[1:]


def dominant_frequencies(freq, amp, k: int = 5) -> pd.DataFrame:
    if len(freq) < 3:
        return pd.DataFrame(columns=["Frequency", "Amplitude"])
    peaks = np.where((amp[1:-1] > amp[:-2]) & (amp[1:-1] >= amp[2:]))[0] + 1
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(amp))])
    order = peaks[np.argsort(amp[peaks])[::-1]][:k]
    return pd.DataFrame({"Frequency": freq[order], "Amplitude": amp[order]})


def autocorrelation(values, max_lag: int = 200):
    x = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)[:200_000]
    n = len(x)
    if n < 8:
        return np.array([]), np.array([])
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom == 0:
        return np.array([]), np.array([])
    max_lag = int(min(max_lag, n - 1))
    size = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, size)
    ac = np.fft.irfft(f * np.conj(f), size)[: max_lag + 1] / denom
    return np.arange(max_lag + 1), ac


# --------------------------------------------------------------------------- automatic findings
def insights(df: pd.DataFrame, num: pd.DataFrame | None = None, corr: pd.DataFrame | None = None) -> list:
    """Plain-language findings. Returns list of (level, text); level is 'info' | 'warn' | 'good'."""
    out = []
    n = len(df)
    ov = overview(df)
    k = kinds(df)
    out.append(("info", f"The table has {ov['rows']:,} rows and {ov['columns']} columns: "
                        f"{ov['numeric']} numeric, {ov['categorical']} categorical/text, {ov['datetime']} date/time."))
    if ov["missing_cells"] == 0:
        out.append(("good", "No missing values anywhere."))
    else:
        miss = (df.isna().mean() * 100).sort_values(ascending=False)
        worst = miss[miss > 0]
        names = ", ".join(f"{c} ({v:.1f}%)" for c, v in worst.head(4).items())
        out.append(("warn", f"{ov['missing_pct']:.2f}% of all cells are missing, spread over {len(worst)} column(s). "
                            f"Most affected: {names}."))
        heavy = [c for c, v in worst.items() if v >= 50]
        if heavy:
            out.append(("warn", f"More than half the values are missing in: {', '.join(map(str, heavy[:6]))}. "
                                "Consider dropping these columns."))
    if ov["duplicates"]:
        out.append(("warn", f"{ov['duplicates']:,} rows are exact duplicates ({100 * ov['duplicates'] / n:.1f}% of the data)."))
    else:
        out.append(("good", "No duplicate rows."))
    const = [c for c in df.columns if _safe_nunique(df[c]) == 1]
    if const:
        out.append(("warn", f"Column(s) with a single constant value carry no information: {', '.join(map(str, const[:8]))}."))
    ids = [c for c in k["categorical"] if n > 20 and _safe_nunique(df[c]) >= 0.95 * df[c].notna().sum() > 0]
    if ids:
        out.append(("info", f"Nearly every value is unique in {', '.join(map(str, ids[:5]))}; these look like IDs or free text."))
    if num is None:
        num = numeric_stats(df)
    if not num.empty:
        skewed = num[num["Skewness"].abs() >= 2].sort_values("Skewness", key=abs, ascending=False)
        if len(skewed):
            names = ", ".join(f"{r.Column} ({r.Skewness:+.1f})" for r in skewed.head(5).itertuples())
            out.append(("info", f"Strongly skewed distributions: {names}. A log scale or transform may help."))
        outl = num[num["Outliers %"] >= 5].sort_values("Outliers %", ascending=False)
        if len(outl):
            names = ", ".join(map(str, outl["Column"].head(5)))
            pct = ", ".join(f"{v:.1f}%" for v in outl["Outliers %"].head(5))
            out.append(("warn", f"Many outliers (1.5×IQR rule) in: {names} — respectively {pct} of their values."))
        normal = num[(num["Normality p"] > 0.05)]
        if len(normal):
            out.append(("info", f"{len(normal)} of {len(num)} numeric column(s) are consistent with a normal distribution "
                                f"(p > 0.05): {', '.join(map(str, normal['Column'].head(6)))}."))
        elif num["Normality p"].notna().any():
            out.append(("info", "None of the numeric columns follow a normal distribution (normality test p ≤ 0.05), "
                                "so rank-based methods (Spearman, Kruskal-Wallis) are the safer choice."))
    if corr is None:
        corr = correlation(df)
    pairs = top_pairs(corr, 50)
    if not pairs.empty:
        strong = pairs[pairs["Correlation"].abs() >= 0.8]
        if len(strong):
            names = "; ".join(f"{r['Column A']} ↔ {r['Column B']} ({r['Correlation']:+.2f})" for _, r in strong.head(5).iterrows())
            out.append(("info", f"{len(strong)} strongly related pair(s) of columns (|r| ≥ 0.8): {names}."))
        else:
            b = pairs.iloc[0]
            out.append(("info", f"No strongly related numeric columns. The strongest link is "
                                f"{b['Column A']} ↔ {b['Column B']} (r = {b['Correlation']:+.2f})."))
    for c in k["categorical"]:
        s = df[c].dropna().astype(str)
        if len(s) and 1 < s.nunique() <= 20:
            share = s.value_counts(normalize=True).iloc[0]
            if share >= 0.9:
                out.append(("info", f"'{c}' is heavily imbalanced: '{s.value_counts().index[0]}' makes up {100 * share:.0f}% of rows."))
    for c in k["datetime"]:
        s = df[c].dropna()
        if len(s):
            out.append(("info", f"'{c}' runs from {s.min()} to {s.max()}."))
    return out
