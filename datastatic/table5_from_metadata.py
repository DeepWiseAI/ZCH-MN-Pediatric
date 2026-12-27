#!/usr/bin/env python3
"""Recompute Table 5 (split distribution) from metadata.csv and compare it cell by cell.

Table 5 of the manuscript reports, for the training, validation and test split,
the number of images, lesions and patients in the non-MN, MN and Total columns.

Counting rules used here, all forced by the 'split' column of metadata.csv:

* images   = rows of metadata.csv (one row per dermoscopic image);
* lesions  = distinct lesion_id values;
* patients = distinct patient_id values that have at least one lesion of the
  class in question.  A child whose lesions fall into both classes therefore
  appears in the non-MN and in the MN column, while the Total column counts that
  child once, so the three columns do not add up.

Splitting is patient level: no patient id occurs in more than one split.

Run
---
    python datastatic/table5_from_metadata.py

Outputs
-------
    datastatic/Table5_from_metadata.csv    one row per split x metric, with the
                                           value transcribed from the manuscript
    datastatic/Table5_from_metadata.xlsx   the same content, two sheets
"""

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
REPO = BASE_DIR.parent
METADATA = REPO / "metadata.csv"
OUT_CSV = BASE_DIR / "Table5_from_metadata.csv"
OUT_XLSX = BASE_DIR / "Table5_from_metadata.xlsx"

SPLITS = [("train", "Training Set"), ("val", "Validation Set"), ("test", "Test Set")]
METRICS = ["Image No.", "Lesion No.", "Patient No."]

# Table 5 of Manuscript_20260709.docx, transcribed as (non-MN, MN, Total).
MANUSCRIPT = {
    ("Training Set", "Image No."): (2909, 5157, 8066),
    ("Training Set", "Lesion No."): (526, 1406, 1932),
    ("Training Set", "Patient No."): (490, 1201, 1636),
    ("Validation Set", "Image No."): (686, 1085, 1771),
    ("Validation Set", "Lesion No."): (111, 303, 414),
    ("Validation Set", "Patient No."): (102, 253, 348),
    ("Test Set", "Image No."): (674, 1105, 1779),
    ("Test Set", "Lesion No."): (123, 296, 419),
    ("Test Set", "Patient No."): (111, 261, 360),
}


def load() -> pd.DataFrame:
    df = pd.read_csv(METADATA, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


def count(df: pd.DataFrame, metric: str, split: str, label):
    part = df[df["split"] == split]
    if label is not None:
        part = part[part["mn_nmn"] == label]
    if metric == "Image No.":
        return int(len(part))
    if metric == "Lesion No.":
        return int(part["lesion_id"].nunique())
    return int(part["patient_id"].nunique())


def main() -> int:
    df = load()
    rows = []
    mismatched = 0
    for split, split_name in SPLITS:
        for metric in METRICS:
            non_mn = count(df, metric, split, "non-MN")
            mn = count(df, metric, split, "MN")
            total = count(df, metric, split, None)
            quoted = MANUSCRIPT[(split_name, metric)]
            got = (non_mn, mn, total)
            mismatched += got != quoted
            overlap = non_mn + mn - total
            rows.append({
                "split": split,
                "metric": metric,
                "repo_non-MN": non_mn,
                "repo_MN": mn,
                "repo_Total": total,
                "manuscript_non-MN": quoted[0],
                "manuscript_MN": quoted[1],
                "manuscript_Total": quoted[2],
                "overlap": overlap,
                "verdict": "一致" if got == quoted else "不一致",
            })
    table = pd.DataFrame(rows)
    table.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    layout = []
    for metric in METRICS:
        row = {"Metric": metric}
        for split, split_name in SPLITS:
            rec = table[(table["split"] == split) & (table["metric"] == metric)].iloc[0]
            row[split_name + " non-MN"] = int(rec["repo_non-MN"])
            row[split_name + " MN"] = int(rec["repo_MN"])
            row[split_name + " Total"] = int(rec["repo_Total"])
        layout.append(row)
    with pd.ExcelWriter(OUT_XLSX) as writer:
        table.to_excel(writer, index=False, sheet_name="逐格比对")
        pd.DataFrame(layout).to_excel(writer, index=False, sheet_name="Table5格式")

    print("patients appearing in more than one split:",
          int((df.groupby("patient_id")["split"].nunique() > 1).sum()))
    for split, split_name in SPLITS:
        both = df[df["split"] == split].groupby("patient_id")["mn_nmn"].nunique()
        print("  {:5s}: patients with both MN and non-MN lesions = {}".format(split, int((both > 1).sum())))

    print()
    print(table.to_string(index=False))
    n_cells = 3 * len(table)
    print()
    print("{}/{} rows and {}/{} cells agree with Table 5".format(
        len(table) - mismatched, len(table), n_cells - mismatched * 3, n_cells))
    print("Saved:", OUT_CSV)
    print("Saved:", OUT_XLSX)
    return 1 if mismatched else 0


if __name__ == "__main__":
    raise SystemExit(main())

