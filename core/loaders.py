"""File loading for DataLens.

Every loader returns (tables, notes):
    tables : dict  name -> pandas.DataFrame
    notes  : list  of plain-language messages about how the file was read
"""
from __future__ import annotations

import io
import json
import os
import re
import warnings

import numpy as np
import pandas as pd

SUPPORTED = [
    "csv", "tsv", "txt", "dat", "xlsx", "xlsm", "xls", "json", "jsonl", "ndjson",
    "mat", "parquet", "feather", "npy", "npz", "h5", "hdf5",
]

MAX_MATRIX_COLS = 500
MAX_STRUCT_ARRAYS = 300


# --------------------------------------------------------------------------- helpers
def _unique_names(names):
    """Trim the names and make them unique. A renamed duplicate never takes a name that exists or was already given."""
    cleaned = [str(n).strip() or "column" for n in names]
    reserved, used, out = set(cleaned), set(), []
    for n in cleaned:
        if n in used:
            i = 1
            while f"{n}_{i}" in reserved or f"{n}_{i}" in used:
                i += 1
            n = f"{n}_{i}"
        used.add(n)
        out.append(n)
    return out


def _drop_unlabelled_empty(df, header, notes):
    """Use original header positions, before pandas assigns placeholder names."""
    empty = [i for i in range(df.shape[1])
             if (i >= len(header) or not str(header[i]).strip()) and df.iloc[:, i].isna().all()]
    if empty and len(empty) < df.shape[1]:
        notes.append(f"{len(empty)} empty column(s) without a header name were ignored.")
        return df.drop(columns=df.columns[empty])
    return df


def _is_number(text) -> bool:
    try:
        float(str(text))
        return True
    except ValueError:
        return False


_THOUSANDS_RE = r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?"
_DECIMAL_COMMA_RE = r"[+-]?\d+,\d+"
_LEADING_ZERO_RE = r"[+-]?0\d+"


def _comma_style(probe: pd.Series) -> str:
    """How commas are used in a text column of numbers: 'thousands' (1,234.5), 'decimal' (1,5) or 'none'/'other'."""
    with_comma = probe[probe.str.contains(",", regex=False)]
    if with_comma.empty:
        return "none"
    if with_comma.str.fullmatch(_THOUSANDS_RE).all():
        return "thousands"
    if with_comma.str.fullmatch(_DECIMAL_COMMA_RE).all() and not probe.str.contains(".", regex=False).any():
        return "decimal"
    return "other"


def _apply_comma_style(text: pd.Series, style: str) -> pd.Series:
    if style == "thousands":
        return text.str.replace(",", "", regex=False)
    if style == "decimal":
        return text.str.replace(",", ".", regex=False)
    return text


def refine_types(df: pd.DataFrame) -> pd.DataFrame:
    """Tidy column names and turn text columns into numbers / dates where they clearly are."""
    df = df.copy()
    df.columns = _unique_names(df.columns)
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            continue
        if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
            continue
        nonnull = s.dropna()
        if nonnull.empty:
            continue
        if nonnull.head(200).map(lambda v: isinstance(v, (list, dict, tuple, set, np.ndarray))).any():
            df[col] = s.map(lambda v: v if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
            continue
        as_text = nonnull.astype(str).str.strip()
        probe = as_text.head(2000)
        if probe.str.fullmatch(_LEADING_ZERO_RE).any():
            continue  # codes such as 00123 are identifiers, not numbers: keep the leading zeros
        comma_style = _comma_style(probe)
        num = pd.to_numeric(_apply_comma_style(probe, comma_style), errors="coerce")
        if num.notna().mean() >= 0.95:
            full = _apply_comma_style(s.astype("string").str.strip(), comma_style)
            df[col] = pd.to_numeric(full, errors="coerce")
            continue
        looks_date = probe.str.contains(r"\d", regex=True).mean() > 0.9 and probe.str.len().median() >= 6
        if looks_date:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    parsed = pd.to_datetime(probe, errors="coerce")
                    if parsed.notna().mean() >= 0.9:
                        df[col] = pd.to_datetime(s, errors="coerce")
                except Exception:
                    pass
    return df


# --------------------------------------------------------------------------- text tables
def _sniff_separator(text: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()][:30]
    if not lines:
        return ","
    best, best_score = None, 0.0
    for sep in [",", ";", "\t", "|"]:
        counts = [ln.count(sep) for ln in lines]
        med = float(np.median(counts))
        if med == 0:
            continue
        consistency = sum(c == med for c in counts) / len(counts)
        score = consistency * 10 + min(med, 50) / 50
        if score > best_score:
            best, best_score = sep, score
    return best if best else r"\s+"


def _bad_row_error(err):
    """A readable error for a row with more values than the header, or None for any other problem."""
    m = re.search(r"Expected (\d+) fields? in line (\d+), saw (\d+)", str(err))
    if not m:
        return None
    expected, line, saw = m.groups()
    return ValueError(f"Line {line} of the file has {saw} values but the header has {expected}. "
                      "Correct or delete that line and import the file again.")


def _leading_zero_dtypes(data: bytes, sep: str, enc: str, kw: dict, header=0) -> dict:
    """Columns of digit codes with leading zeros (00123). Reading them as text keeps the zeros."""
    try:
        probe = pd.read_csv(io.BytesIO(data), sep=sep, encoding=enc, dtype=str, nrows=5000,
                            on_bad_lines="skip", header=header, **kw)
    except Exception:
        return {}
    out = {}
    for c in probe.columns:
        v = probe[c].dropna().str.strip()
        if len(v) and v.str.fullmatch(_LEADING_ZERO_RE).any() and v.str.fullmatch(r"\d+").all():
            out[c] = str
    return out


def _load_text(data: bytes, ext: str):
    notes = []
    head = data[:200_000].decode("utf-8", errors="ignore")
    sep = "\t" if ext == "tsv" else _sniff_separator(head)
    kw = {"engine": "python"} if sep == r"\s+" else {"engine": "c", "low_memory": False}
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            # Reading the header as a record makes the parser check the first data
            # row's width. Otherwise pandas may turn an extra field into an index.
            preview = pd.read_csv(io.BytesIO(data), sep=sep, encoding=enc, header=None,
                                  nrows=2, dtype=str, na_filter=False, **kw)
            header = preview.iloc[0].tolist()
            header_row = None if all(_is_number(value) for value in header) else 0
            dtypes = _leading_zero_dtypes(data, sep, enc, kw, header=header_row)
            df = pd.read_csv(io.BytesIO(data), sep=sep, encoding=enc,
                             header=header_row, dtype=dtypes or None, **kw)
            break
        except UnicodeDecodeError:
            continue
        except pd.errors.ParserError as err:
            raise (_bad_row_error(err) or err) from None
    else:
        raise ValueError("Could not decode this text file.")
    if header_row is None:
        df.columns = [f"col_{i + 1}" for i in range(df.shape[1])]
        notes.append("No header row was found, so columns were named col_1, col_2, ...")
    else:
        df = _drop_unlabelled_empty(df, header, notes)
    shown = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe", r"\s+": "whitespace"}[sep]
    notes.append(f"Read as {shown}-separated text.")
    return {"data": df}, notes


# --------------------------------------------------------------------------- arrays -> tables
def arrays_to_tables(arrays: dict, scalars: dict | None = None):
    """Turn named numeric arrays (from .mat / .npy / .npz / .h5) into tables."""
    notes, tables, vectors = [], {}, {}
    scalars = dict(scalars or {})
    for name, arr in arrays.items():
        try:
            arr = np.asarray(arr)
        except Exception:
            continue
        if arr.dtype == object or arr.dtype.kind in "SUV":
            if arr.dtype.kind in "SU" and arr.ndim == 1 and arr.size > 1:
                vectors.setdefault(arr.size, {})[name] = arr.astype(str)
            elif arr.size == 1:
                scalars[name] = str(arr.reshape(-1)[0])
            continue
        if np.iscomplexobj(arr):
            arr = np.abs(arr)
            notes.append(f"'{name}' is complex; its magnitude is shown.")
        arr = np.squeeze(arr)
        if arr.ndim == 0:
            scalars[name] = arr.item()
        elif arr.ndim == 1:
            if arr.size == 1:
                scalars[name] = arr.item()
            else:
                vectors.setdefault(arr.size, {})[name] = arr
        else:
            if arr.ndim > 2:
                notes.append(f"'{name}' has shape {arr.shape}; it was flattened to 2-D.")
                arr = arr.reshape(arr.shape[0], -1)
            if arr.shape[0] < arr.shape[1]:
                arr = arr.T
                notes.append(f"'{name}' was turned so each row is one sample ({arr.shape[0]} rows x {arr.shape[1]} columns).")
            if arr.shape[1] > MAX_MATRIX_COLS:
                notes.append(f"'{name}' has {arr.shape[1]} columns; only the first {MAX_MATRIX_COLS} are loaded.")
                arr = arr[:, :MAX_MATRIX_COLS]
            cols = [f"{name}_{i + 1}" for i in range(arr.shape[1])]
            tables[name] = pd.DataFrame(arr, columns=cols)
    regrouped = {}
    for length, group in vectors.items():
        for name, arr in group.items():
            parent = name.rsplit(".", 1)[0] if "." in name else ""
            regrouped.setdefault((parent, length), {})[name] = arr
    groups = sorted(regrouped.items(), key=lambda kv: -kv[0][1])
    for (parent, length), group in groups:
        if len(group) == 1:
            key = next(iter(group))
        elif parent:
            key = parent
            group = {n.rsplit(".", 1)[1]: a for n, a in group.items()}
        elif len(groups) == 1 and not tables:
            key = "data"
        else:
            key = f"variables with {length} samples"
        while key in tables:
            key += "_"
        tables[key] = pd.DataFrame(group)
    if scalars:
        sc = pd.DataFrame({"name": list(scalars.keys()), "value": [str(v) for v in scalars.values()]})
        tables["single values"] = sc
        if len(tables) == 1:
            notes.append("This file only holds single values (no arrays).")
    return tables, notes


# --------------------------------------------------------------------------- MATLAB
def _walk_mat(prefix, obj, arrays, scalars, notes, depth=0):
    if len(arrays) > MAX_STRUCT_ARRAYS or depth > 8:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).startswith("__"):
                continue
            _walk_mat(f"{prefix}.{k}" if prefix else str(k), v, arrays, scalars, notes, depth + 1)
    elif isinstance(obj, (list, tuple)) or (isinstance(obj, np.ndarray) and obj.dtype == object):
        items = list(obj.reshape(-1)) if isinstance(obj, np.ndarray) else list(obj)
        if not items:
            return
        if all(isinstance(it, dict) for it in items):
            rows = []
            for i, it in enumerate(items):
                row = {}
                for k, v in it.items():
                    if isinstance(v, (str, bool, int, float, np.generic)):
                        row[k] = v
                    elif isinstance(v, np.ndarray) and v.size == 1 and v.dtype != object:
                        row[k] = v.reshape(-1)[0]
                    else:
                        _walk_mat(f"{prefix}[{i + 1}].{k}", v, arrays, scalars, notes, depth + 1)
                rows.append(row)
            if any(rows):
                arrays[f"__table__{prefix}"] = pd.DataFrame(rows)
        elif all(isinstance(it, (str, bool, int, float, np.generic)) for it in items):
            try:
                arrays[prefix] = np.array(items)
            except Exception:
                pass
        else:
            for i, it in enumerate(items[:200]):
                _walk_mat(f"{prefix}[{i + 1}]", it, arrays, scalars, notes, depth + 1)
    elif isinstance(obj, np.ndarray):
        arrays[prefix] = obj
    elif isinstance(obj, (str, bool, int, float, np.generic)):
        scalars[prefix] = obj


def _load_hdf5(data: bytes, matlab: bool):
    import h5py

    arrays, scalars, notes, skipped = {}, {}, [], 0
    with h5py.File(io.BytesIO(data), "r") as f:
        def visit(name, node):
            nonlocal skipped
            if name.startswith("#refs#") or name.startswith("#subsystem#"):
                return
            if not isinstance(node, h5py.Dataset) or len(arrays) > MAX_STRUCT_ARRAYS:
                return
            cls = node.attrs.get("MATLAB_class", b"")
            cls = cls.decode() if isinstance(cls, bytes) else str(cls)
            key = name.replace("/", ".")
            try:
                if node.dtype.kind == "O" or cls in ("cell", "struct", "table", "string", "categorical"):
                    skipped += 1
                    return
                val = node[()]
                if cls == "char":
                    scalars[key] = "".join(chr(int(c)) for c in np.asarray(val).reshape(-1))
                    return
                val = np.asarray(val)
                if val.dtype.names and {"real", "imag"} <= set(val.dtype.names):
                    val = val["real"] + 1j * val["imag"]
                arrays[key] = val.T if (matlab and val.ndim >= 2) else val
            except Exception:
                skipped += 1
        f.visititems(visit)
    if skipped:
        notes.append(f"{skipped} item(s) (cell arrays, MATLAB tables or strings) could not be read as plain numbers and were skipped.")
    tables, n2 = arrays_to_tables(arrays, scalars)
    return tables, notes + n2


def _load_mat(data: bytes):
    import scipy.io

    if b"\x89HDF\r\n\x1a\n" in data[:2048]:
        tables, notes = _load_hdf5(data, matlab=True)
        return tables, ["MATLAB v7.3 file."] + notes
    try:
        raw = scipy.io.loadmat(io.BytesIO(data), simplify_cells=True)
    except NotImplementedError:
        tables, notes = _load_hdf5(data, matlab=True)
        return tables, ["MATLAB v7.3 file."] + notes
    except ValueError as e:
        if "HDF" in str(e) or "v7.3" in str(e):
            tables, notes = _load_hdf5(data, matlab=True)
            return tables, ["MATLAB v7.3 file."] + notes
        raise
    arrays, scalars, notes = {}, {}, []
    opaque = [k for k in raw if k == "__function_workspace__"]
    _walk_mat("", {k: v for k, v in raw.items() if not k.startswith("__")}, arrays, scalars, notes)
    direct = {k[len("__table__"):]: v for k, v in arrays.items() if k.startswith("__table__")}
    arrays = {k: v for k, v in arrays.items() if not k.startswith("__table__")}
    tables, n2 = arrays_to_tables(arrays, scalars)
    for k, v in direct.items():
        tables[k if k not in tables else k + " (fields)"] = v
    if opaque:
        notes.append("This file contains MATLAB objects (e.g. table/timetable/string). Those cannot be read outside "
                     "MATLAB; in MATLAB use table2struct(T,'ToScalar',true) or writetable(T,'file.csv') first.")
    if len(arrays) > MAX_STRUCT_ARRAYS:
        notes.append(f"The file is deeply nested; only the first {MAX_STRUCT_ARRAYS} arrays were loaded.")
    return tables, notes + n2


# --------------------------------------------------------------------------- JSON
def _scalar(v):
    return v is None or isinstance(v, (str, int, float, bool))


def _json_tables(obj, name="data", depth=0):
    tables = {}
    if isinstance(obj, list):
        if not obj:
            return tables
        if all(isinstance(x, dict) for x in obj):
            tables[name] = pd.json_normalize(obj, max_level=4)
        elif all(_scalar(x) for x in obj):
            tables[name] = pd.DataFrame({name: obj})
        elif all(isinstance(x, list) for x in obj):
            if all(isinstance(c, str) for c in obj[0]) and len(obj) > 1 and not all(isinstance(c, str) for c in obj[1]):
                tables[name] = pd.DataFrame(obj[1:], columns=_unique_names(obj[0]))
            else:
                tables[name] = pd.DataFrame(obj)
                tables[name].columns = [f"col_{i + 1}" for i in range(tables[name].shape[1])]
        else:
            tables[name] = pd.DataFrame({name: [json.dumps(x) if not _scalar(x) else x for x in obj]})
        return tables
    if isinstance(obj, dict):
        vals = list(obj.values())
        lists = [v for v in vals if isinstance(v, list)]
        if vals and len(lists) == len(vals) and len({len(v) for v in lists}) == 1 and all(
                all(_scalar(x) for x in v) for v in lists):
            tables[name] = pd.DataFrame(obj)
            return tables
        if len(vals) > 1 and all(isinstance(v, dict) for v in vals):
            keysets = [set(v.keys()) for v in vals]
            common = set.intersection(*keysets)
            if common and len(common) >= 0.5 * max(len(k) for k in keysets):
                df = pd.json_normalize(vals, max_level=3)
                df.insert(0, "key", list(obj.keys()))
                tables[name] = df
                return tables
        leftovers = {}
        for k, v in obj.items():
            if depth < 4 and isinstance(v, (list, dict)) and v:
                sub = _json_tables(v, str(k), depth + 1)
                usable = {n: t for n, t in sub.items() if len(t) > 1 or t.shape[1] > 1}
                if usable:
                    for n, t in usable.items():
                        key = n
                        while key in tables:
                            key += "_"
                        tables[key] = t
                    continue
            leftovers[k] = v
        scal = {k: v for k, v in leftovers.items() if _scalar(v)}
        if scal and (not tables or len(scal) > 1):
            if tables:
                tables[f"{name} (single values)"] = pd.DataFrame(
                    {"name": list(scal.keys()), "value": [str(v) for v in scal.values()]})
            else:
                tables[name] = pd.json_normalize(obj, max_level=4)
        return tables
    return tables


def _json_lines(text: str) -> list:
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"This is not valid JSON (line {number}, column {e.colno}: {e.msg}).") from None
    return rows


def _load_json(data: bytes, ext: str):
    text = data.decode("utf-8-sig", errors="replace")
    notes = []
    if ext in ("jsonl", "ndjson"):
        return {"data": pd.json_normalize(_json_lines(text), max_level=4)}, ["Read as JSON Lines."]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return {"data": pd.json_normalize(_json_lines(text), max_level=4)}, ["Read as JSON Lines (one record per line)."]
    tables = _json_tables(obj)
    if not tables:
        raise ValueError("No table-like data was found in this JSON file.")
    if len(tables) > 1:
        notes.append(f"The JSON holds {len(tables)} separate tables; pick one in the sidebar.")
    return tables, notes


# --------------------------------------------------------------------------- entry point
def load_file(name: str, data: bytes):
    ext = os.path.splitext(name)[1].lower().lstrip(".")
    if ext in ("csv", "tsv", "txt", "dat", "json", "jsonl", "ndjson") and not data.strip():
        raise ValueError("The file is empty.")
    if ext in ("csv", "tsv", "txt", "dat"):
        tables, notes = _load_text(data, ext)
    elif ext in ("xlsx", "xlsm", "xls"):
        tables, notes = {}, []
        with pd.ExcelFile(io.BytesIO(data)) as book:
            for name in book.sheet_names:
                sheet = pd.read_excel(book, sheet_name=name)
                if sheet.empty:
                    continue
                if any(str(c).startswith("Unnamed:") for c in sheet.columns):
                    raw = pd.read_excel(book, sheet_name=name, header=None, nrows=1, na_filter=False)
                    header = raw.iloc[0].tolist() if len(raw) else []
                    sheet = _drop_unlabelled_empty(sheet, header, notes)
                tables[name] = sheet
        if len(tables) != 1:
            notes.append(f"Workbook with {len(tables)} non-empty sheet(s).")
    elif ext in ("json", "jsonl", "ndjson"):
        tables, notes = _load_json(data, ext)
    elif ext == "mat":
        tables, notes = _load_mat(data)
    elif ext in ("h5", "hdf5"):
        tables, notes = _load_hdf5(data, matlab=False)
    elif ext == "parquet":
        tables, notes = {"data": pd.read_parquet(io.BytesIO(data))}, []
    elif ext == "feather":
        tables, notes = {"data": pd.read_feather(io.BytesIO(data))}, []
    elif ext == "npy":
        arr = np.load(io.BytesIO(data), allow_pickle=False)
        tables, notes = arrays_to_tables({os.path.splitext(os.path.basename(name))[0]: arr})
    elif ext == "npz":
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            tables, notes = arrays_to_tables({k: z[k] for k in z.files})
    else:
        raise ValueError(f"'.{ext}' files are not supported. Supported: {', '.join(SUPPORTED)}")
    clean = {}
    for k, df in tables.items():
        if df is None or df.shape[1] == 0:
            continue
        df = refine_types(df.reset_index(drop=True))
        if df.shape[0] and df.shape[1]:
            clean[k] = df
    if not clean:
        raise ValueError("The file was opened but no usable table of data was found in it.")
    return clean, notes
