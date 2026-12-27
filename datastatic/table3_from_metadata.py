#!/usr/bin/env python3
"""Reproduce manuscript Table 3 (cohort characteristics) from metadata.csv.

Input : ../metadata.csv (one row per image; 11,616 rows, 10 columns)
Output: ./Table3_from_metadata.csv

Counting rules
--------------
Patient / Male / Female / Age : patient-level NON-EXCLUSIVE counts, i.e. one
    record per (patient_id, diagnosis) pair.  A patient with lesions of two
    diagnostic categories appears in both columns, so the Total column
    (2,437) exceeds the number of unique patients (2,344).
Lesion location : lesion-level counts from de-duplicated lesion_id, taken as a
    crosstab of anatom_site_general x diagnosis.  Percentages are COLUMN-WISE,
    i.e. within each diagnostic category; the Total column uses the site count
    divided by all 2,765 lesions.
Lesion No. / Image No. : de-duplicated lesion_id / all image rows.
Age Total : mean over de-duplicated patient_id (2,344), not the mean of the
    ten diagnosis-wise means.
"""

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PATIENT_METADATA = BASE_DIR.parent / "metadata.csv"
OUT_CSV = BASE_DIR / "Table3_from_metadata.csv"

DIAGNOSES = ["Nevi", "NMN", "NS", "BN", "Other-MN", "CALM", "NO", "PS", "Fre", "Other-non-MN"]

SITE_MAP = {
    "scalp": "Scalp",
    "face/neck": "Face/neck",
    "torso": "Torso",
    "upper extremity": "Upper extremity",
    "lower extremity": "Lower extremity",
    "oral/genital": "Oral/genital",
    "palms/soles": "Palms/soles",
}
SITE_ORDER = list(SITE_MAP.keys())


def fmt_count_pct(count: int, denominator: int, is_total: bool = False) -> str:
    if is_total:
        return f"{count} (100%)"
    return f"{count} ({count / denominator * 100:.2f}%)"


def fmt_age(value: float) -> str:
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


def main() -> None:
    if not PATIENT_METADATA.is_file():
        raise SystemExit(f"metadata.csv not found: {PATIENT_METADATA}")
    df = pd.read_csv(PATIENT_METADATA, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    # Patient-level diagnosis records: one row per patient-diagnosis pair.
    patient_diag = df.drop_duplicates(["patient_id", "diagnosis"])
    patient_counts = patient_diag.groupby("diagnosis").size().reindex(DIAGNOSES, fill_value=0)
    male_counts = (
        patient_diag[patient_diag["sex"] == "male"]
        .groupby("diagnosis").size().reindex(DIAGNOSES, fill_value=0)
    )
    female_counts = (
        patient_diag[patient_diag["sex"] == "female"]
        .groupby("diagnosis").size().reindex(DIAGNOSES, fill_value=0)
    )
    age_means = patient_diag.groupby("diagnosis")["age"].mean().reindex(DIAGNOSES)

    total_patient_records = int(patient_counts.sum())
    total_male_records = int(male_counts.sum())
    total_female_records = int(female_counts.sum())
    total_age_mean = df.drop_duplicates("patient_id")["age"].mean()

    # Lesion-level counts.
    lesion_df = df.drop_duplicates("lesion_id")
    lesion_counts = lesion_df.groupby("diagnosis").size().reindex(DIAGNOSES, fill_value=0)
    total_lesions = int(lesion_counts.sum())

    site_counts = (
        pd.crosstab(lesion_df["anatom_site_general"], lesion_df["diagnosis"])
        .reindex(index=SITE_ORDER, columns=DIAGNOSES, fill_value=0)
    )

    # Image-level counts.
    image_counts = df.groupby("diagnosis").size().reindex(DIAGNOSES, fill_value=0)
    total_images = int(image_counts.sum())

    rows = []

    rows.append(
        ["Patient"]
        + [fmt_count_pct(int(patient_counts[d]), total_patient_records) for d in DIAGNOSES]
        + [fmt_count_pct(total_patient_records, total_patient_records, is_total=True)]
    )
    rows.append(
        ["Male"]
        + [fmt_count_pct(int(male_counts[d]), total_male_records) for d in DIAGNOSES]
        + [fmt_count_pct(total_male_records, total_male_records, is_total=True)]
    )
    rows.append(
        ["Female"]
        + [fmt_count_pct(int(female_counts[d]), total_female_records) for d in DIAGNOSES]
        + [fmt_count_pct(total_female_records, total_female_records, is_total=True)]
    )
    rows.append(
        ["Age"]
        + [fmt_age(float(age_means[d])) for d in DIAGNOSES]
        + [f"{total_age_mean:.2f}"]
    )

    # Blank separator row corresponding to "Lesion location" in the manuscript.
    rows.append(["Lesion location"] + [""] * len(DIAGNOSES) + [""])

    for site in SITE_ORDER:
        row = [SITE_MAP[site]]
        for diagnosis in DIAGNOSES:
            count = int(site_counts.loc[site, diagnosis])
            row.append(fmt_count_pct(count, int(lesion_counts[diagnosis])))
        site_total = int(site_counts.loc[site].sum())
        row.append(fmt_count_pct(site_total, total_lesions))
        rows.append(row)

    rows.append(["Other information"] + [""] * len(DIAGNOSES) + [""])
    rows.append(
        ["Lesion No."]
        + [fmt_count_pct(int(lesion_counts[d]), total_lesions) for d in DIAGNOSES]
        + [fmt_count_pct(total_lesions, total_lesions, is_total=True)]
    )
    rows.append(
        ["Image No."]
        + [fmt_count_pct(int(image_counts[d]), total_images) for d in DIAGNOSES]
        + [fmt_count_pct(total_images, total_images, is_total=True)]
    )

    table = pd.DataFrame(rows, columns=["Category"] + DIAGNOSES + ["Total"])
    table.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(table.to_string(index=False))

    # Denominators that the table relies on, printed for auditability.
    diag_per_patient = df.drop_duplicates(["patient_id", "diagnosis"]).groupby("patient_id").size()
    print("\nDenominators")
    print(f"  images (rows)                  : {len(df)}")
    print(f"  unique lesions                 : {df['lesion_id'].nunique()}")
    print(f"  unique patients                : {df['patient_id'].nunique()}")
    print(f"  patient x diagnosis records    : {total_patient_records}")
    print(f"  patients with >1 diagnosis     : {int((diag_per_patient > 1).sum())}")
    print(
        "  MN lesions / non-MN lesions    : "
        f"{int((lesion_df['mn_nmn'] == 'MN').sum())} / {int((lesion_df['mn_nmn'] == 'non-MN').sum())}"
    )
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
