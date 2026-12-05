import io
import unittest
from pathlib import Path

import pandas as pd
from streamlit import config

from core.analysis import overview
from core.loaders import load_file
from core.report import build_html


def csv_table(text):
    tables, _ = load_file("input.csv", text.encode())
    return tables["data"]


class ImportTests(unittest.TestCase):
    def test_first_wide_record(self):
        with self.assertRaisesRegex(ValueError, "Line 2 .*3 values .*2"):
            csv_table("a,b\n1,2,3\n4,5,6\n")

    def test_later_wide_record(self):
        with self.assertRaisesRegex(ValueError, "Line 3 .*3 values .*2"):
            csv_table("a,b\n1,2\n3,4,5\n")

    def test_quoted_fields_and_short_row(self):
        table = csv_table('id,reading\n001,"a,b"\n002,"c\nd"\n003\n')
        self.assertEqual(table["id"].tolist(), ["001", "002", "003"])
        self.assertEqual(table["reading"].iloc[:2].tolist(), ["a,b", "c\nd"])
        self.assertTrue(pd.isna(table["reading"].iloc[2]))

    def test_explicit_and_blank_headers(self):
        for name in ["measurement", "Unnamed: sensor", "Unnamed: 2"]:
            with self.subTest(name=name):
                table = csv_table(f"id,{name},\n1,,\n2,,\n")
                self.assertEqual(table.columns.tolist(), ["id", name])
                self.assertEqual(overview(table)["missing_pct"], 50)

    def test_duplicate_headers_keep_values(self):
        table = csv_table("id, id ,id_1\na,b,c\n")
        self.assertEqual(table.iloc[0].to_dict(), {"id": "a", "id_2": "b", "id_1": "c"})

    def test_headerless_numeric(self):
        table = csv_table("001,5\n002,6\n")
        self.assertEqual(table.to_dict("list"), {"col_1": ["001", "002"], "col_2": [5, 6]})

    def test_excel_empty_headers(self):
        buf = io.BytesIO()
        pd.DataFrame([[1, None, None, 5]], columns=["id", "", "Unnamed: sensor", "value"]).to_excel(buf, index=False)
        tables, _ = load_file("input.xlsx", buf.getvalue())
        self.assertEqual(tables["Sheet1"].columns.tolist(), ["id", "Unnamed: sensor", "value"])

    def test_sample_report(self):
        path = Path(__file__).resolve().parents[1] / "sample_data" / "sample_synthetic_plant.csv"
        tables, _ = load_file(path.name, path.read_bytes())
        self.assertIn("<!doctype html>", build_html(tables["data"], path.name))

    def test_streamlit_configuration(self):
        self.assertEqual(config.get_option("server.maxUploadSize"), 4000)
