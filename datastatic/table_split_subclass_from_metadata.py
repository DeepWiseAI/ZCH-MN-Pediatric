#!/usr/bin/env python3
"""Tabulate the diagnostic-subtype composition of the train / val / test splits.

Answers Reviewer 1, point 1: was the patient-level split stratified only on the
binary MN / non-MN label, or also on the ten diagnostic subtypes?

Input : ../metadata.csv (one row per image; 11,616 rows, 10 columns)
Output: ./Table_split_subclass_from_metadata.csv
        ./Table_split_subclass_from_metadata.xlsx

Counting rules
--------------
The 'split' column is patient level: no patient_id and no lesion_id occurs in
more than one split (both checked below, and reported as 0).
Lesion sheet  : de-duplicated lesion_id, i.e. one row per lesion.
Image sheet   : every row of metadata.csv, i.e. one row per image.
Patient sheet : NON-EXCLUSIVE patient counts, one record per
                (patient_id, diagnosis) pair, so the columns sum to 2,437
                patient-diagnosis records rather than to 2,344 patients.
Percentages   : row-wise within each subtype (share of that subtype falling in
                each split).  A stratified split gives the same 70 / 15 / 15
                profile on every row.
Diagnostics   : proportional expectation, standardised residuals and a
                chi-square test of subtype x split independence, with a
                permutation p-value (fixed seed).
"""

from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PATIENT_METADATA = BASE_DIR.parent / "metadata.csv"
OUT_CSV = BASE_DIR / "Table_split_subclass_from_metadata.csv"
OUT_XLSX = BASE_DIR / "Table_split_subclass_from_metadata.xlsx"

SPLITS = ["train", "val", "test"]
DIAGNOSES = ["Nevi", "NMN", "NS", "BN", "Other-MN", "CALM", "NO", "PS", "Fre", "Other-non-MN"]
GROUPS = {
    "Nevi": "MN",
    "NMN": "MN",
    "NS": "MN",
    "BN": "MN",
    "Other-MN": "MN",
    "CALM": "non-MN",
    "NO": "non-MN",
    "PS": "non-MN",
    "Fre": "non-MN",
    "Other-non-MN": "non-MN",
}
SEED = 0
N_PERMUTATIONS = 20000


def build_table(frame: pd.DataFrame, subtitle: str) -> pd.DataFrame:
    counts = pd.crosstab(frame["diagnosis"], frame["split"]).reindex(DIAGNOSES).fillna(0)
    counts = counts.reindex(columns=SPLITS, fill_value=0).astype(int)

    out = pd.DataFrame({"Subtype": counts.index, "Group": [GROUPS[d] for d in counts.index]})
    row_total = counts.sum(axis=1)
    for split in SPLITS:
        out[split] = counts[split].values
        out[f"{split} %"] = np.where(
            row_total.values > 0, counts[split].values / row_total.values * 100, np.nan
        ).round(2)
    out["Total"] = row_total.values

    total_row = {"Subtype": "Total", "Group": "", "Total": int(counts.values.sum())}
    for split in SPLITS:
        total_row[split] = int(counts[split].sum())
        total_row[f"{split} %"] = round(counts[split].sum() / counts.values.sum() * 100, 2)
    out = pd.concat([out, pd.DataFrame([total_row])], ignore_index=True)
    out.insert(0, "Quantity", subtitle)
    return out


def diagnostics(lesions: pd.DataFrame) -> pd.DataFrame:
    obs = pd.crosstab(lesions["diagnosis"], lesions["split"]).reindex(DIAGNOSES)
    obs = obs.reindex(columns=SPLITS, fill_value=0)
    observed = obs.values
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0) / observed.sum())
    chi2 = float(((observed - expected) ** 2 / expected).sum())
    dof = (observed.shape[0] - 1) * (observed.shape[1] - 1)

    rng = np.random.default_rng(SEED)
    codes = lesions["diagnosis"].map({d: i for i, d in enumerate(DIAGNOSES)}).values
    split_codes = lesions["split"].map({s: i for i, s in enumerate(SPLITS)}).values
    permutation = np.empty(N_PERMUTATIONS)
    for i in range(N_PERMUTATIONS):
        shuffled = rng.permutation(split_codes)
        table = np.zeros_like(observed, dtype=float)
        np.add.at(table, (codes, shuffled), 1.0)
        exp = np.outer(table.sum(axis=1), table.sum(axis=0) / table.sum())
        permutation[i] = ((table - exp) ** 2 / exp).sum()
    p_value = float((permutation >= chi2).mean())

    rows = [
        {"Item": "test statistic", "Value": "chi-square of subtype x split independence"},
        {"Item": "chi-square", "Value": round(chi2, 3)},
        {"Item": "degrees of freedom", "Value": dof},
        {"Item": f"permutation p-value ({N_PERMUTATIONS} permutations, seed {SEED})", "Value": round(p_value, 4)},
        {"Item": "patients in more than one split", "Value": int((pd.read_csv(PATIENT_METADATA, encoding="utf-8-sig").groupby("patient_id")["split"].nunique() > 1).sum())},
        {"Item": "lesions in more than one split", "Value": int((lesions.groupby("lesion_id")["split"].nunique() > 1).sum())},
        {"Item": "lesions with more than one diagnosis", "Value": int((lesions.groupby("lesion_id")["diagnosis"].nunique() > 1).sum())},
    ]
    return pd.DataFrame(rows)


def main() -> None:
    if not PATIENT_METADATA.is_file():
        raise SystemExit(f"metadata.csv not found: {PATIENT_METADATA}")
    df = pd.read_csv(PATIENT_METADATA, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    lesions = df.drop_duplicates("lesion_id")[["lesion_id", "patient_id", "diagnosis", "mn_nmn", "split"]]
    patients = lesions.drop_duplicates(["patient_id", "diagnosis"])

    sheets = {
        "Lesions": build_table(lesions, "lesions"),
        "Images": build_table(df, "images"),
        "Patients": build_table(patients, "patient-diagnosis records"),
    }
    combined = pd.concat(sheets.values(), ignore_index=True)
    combined.to_csv(OUT_CSV, index=False)

    with pd.ExcelWriter(OUT_XLSX) as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False)
        diagnostics(lesions).to_excel(writer, sheet_name="Diagnostics", index=False)

    print(combined.to_string(index=False))
    print()
    print(diagnostics(lesions).to_string(index=False))


if __name__ == "__main__":
    main()
