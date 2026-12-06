# DataLens
[![CI](https://github.com/rizafulislam/DataLens/actions/workflows/WORKFLOW_FILE.yml/badge.svg)](https://github.com/rizafulislam/DataLens/actions/workflows/WORKFLOW_FILE.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

Add a data file, get its complete analysis: overview, data quality, statistics,
charts, relationships, trends/signals, and a downloadable report.

A local, private data-exploration app built with [Streamlit](https://streamlit.io) and
[Plotly](https://plotly.com/python/). Nothing is uploaded anywhere; everything runs on your computer.

Author: Md. Rizaful Islam · [MIT License](LICENSE)

![DataLens screenshot](docs/screenshot.png)

## Start it

**Windows:** double-click **`Run DataLens.bat`**.

- The first start creates a private Python environment in `.venv` and installs the
  libraries (needs internet, takes a few minutes). After that it starts in seconds
  and works offline.
- DataLens opens in your web browser. Keep the black window open while you use it;
  close that window to stop DataLens.
- Needs Python 3.10 or newer on the computer.

**macOS / Linux** (or Windows by hand):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python launch.py
```

## Use it

1. Drag one or more files onto **Add data files** in the left panel
   (or click *Try it with sample data*).
2. Go through the tabs.
3. In **Report**, press *Build report* to save everything as one HTML file
   (interactive charts, opens in any browser, print to PDF with Ctrl+P).

| Tab | What it shows |
|---|---|
| Overview | Size, column types, automatic key findings, column list, the raw rows |
| Data quality | Missing values (per column and where they sit), outliers, duplicates, suspicious columns |
| Statistics | Mean, std, quartiles, skewness, kurtosis, CV, normality test; category counts; group comparison with ANOVA / Kruskal-Wallis |
| Distributions | Histogram + box plot per column, or all numeric columns at once |
| Relationships | Pearson / Spearman heatmap, strongest pairs, scatter with linear fit, scatter matrix |
| Trends & signals | Line plots against row number or time, smoothing, FFT spectrum, dominant frequencies, autocorrelation |
| Chart builder | Make your own scatter, line, bar, histogram, box, violin, density heatmap or 3-D scatter |
| Report | HTML report, statistics as Excel, the table as CSV |

## Supported files

`.csv .tsv .txt .dat` (separator and header detected automatically) · `.xlsx .xlsm .xls`
(every sheet) · `.json .jsonl .ndjson` (nested JSON is split into tables) · `.mat`
(all MATLAB versions including v7.3; structs are unpacked) · `.parquet .feather` ·
`.npy .npz` · `.h5 .hdf5`

When a file holds several tables (Excel sheets, MATLAB variables of different
lengths, nested JSON), choose one under **Table inside this file** in the left panel.

Note on MATLAB: `table`, `timetable` and `string` objects cannot be read outside
MATLAB. Save them first with `writetable(T,'file.csv')` or convert with
`table2struct(T,'ToScalar',true)`.

## Good to know

- Nothing is uploaded anywhere; everything runs on this computer.
- For very large files use *Or open by file path* in the left panel.
- Charts draw at most 20,000 points for speed; statistics always use every row.
- Text columns of numbers are converted automatically. Thousands separators (`1,234.5`) and
  decimal commas (`1,5`) are both understood, and codes with leading zeros (`00123`, zip codes,
  IDs) are kept as text so the zeros are not lost.
- Nothing is dropped silently. A text row with more values than the header stops the import and names the
  line to fix. Empty columns that have a header name are kept, so they count as missing data (only empty
  columns with no header name, such as from a trailing comma, are ignored).
- The files in `sample_data` are synthetic (computer-generated), for trying the app only.

## Folder layout

```
DataLens/
  Run DataLens.bat     start here (Windows)
  launch.py            starts the app and opens the browser (any system)
  app.py               the user interface
  core/loaders.py      reading each file format
  core/analysis.py     statistics and automatic findings
  core/charts.py       all charts
  core/report.py       HTML report and Excel export
  requirements.txt     libraries
  sample_data/         synthetic example files
  .streamlit/          app theme and settings
  LICENSE              MIT
```
