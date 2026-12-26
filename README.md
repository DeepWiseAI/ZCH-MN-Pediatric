# ZCH-MN-Pediatric

Metadata, cohort statistics and baseline classification results for the pediatric
dermoscopic dataset of melanocytic nevi and their clinical mimics described in the
accompanying data descriptor.

The dataset consists of dermoscopic images of pigmented skin lesions from children
and adolescents (age 0-17 years). Images are not distributed in this repository;
they are available from the data record cited in the Data Availability statement of
the manuscript. This repository contains the image-level metadata, the analysis
scripts and the baseline results.

## Contents

| Path | Description |
| --- | --- |
| `metadata.csv` | Image-level metadata for the whole cohort (11,616 images) |
| `datastatic/table3_from_metadata.py` | Script that reproduces the cohort characteristics table |
| `datastatic/Table3_from_metadata.csv` | Output of the script above |
| `datastatic/verify_manuscript_numbers.py` | Script that reproduces every number quoted in the manuscript and flags any mismatch |
| `datastatic/manuscript_number_check.csv` and `.xlsx` | Output of the script above (one row per manuscript number) |
| `lesioncls/` | Lesion-level (MN vs. non-MN) classification code, checkpoints and data lists |
| `lesionseg/` | Lesion segmentation code, trained models and utilities |
| `results_new_splits_open_ZCH_test/` | Per-model test metrics and confusion matrices |

## metadata.csv

One row per dermoscopic image, because a single lesion is documented by one or
more images. The file has 11,616 rows and 10 columns and contains no missing
values.

| Column | Values | Meaning |
| --- | --- | --- |
| `patient_id` | e.g. `ZCH0001` | De-identified patient identifier |
| `lesion_id` | e.g. `ID0001` | De-identified lesion identifier, unique within a patient |
| `image_name` | e.g. `02141.jpeg` | Image file name |
| `sex` | `male`, `female` | Patient sex |
| `age` | integer, 0-17 | Age in years at the time of imaging |
| `anatom_site_general` | `scalp`, `face/neck`, `torso`, `upper extremity`, `lower extremity`, `oral/genital`, `palms/soles` | Anatomical site |
| `diagnosis` | `Nevi`, `NMN`, `NS`, `BN`, `Other-MN`, `CALM`, `NO`, `PS`, `Fre`, `Other-non-MN` | Diagnostic category (see manuscript Table 2 for definitions) |
| `mn_nmn` | `MN`, `non-MN` | Binary label used for classification |
| `target` | `1`, `0` | Numeric encoding of `mn_nmn` (`MN` = 1) |
| `split` | `train`, `val`, `test` | Data split used for the baseline experiments |

Cohort at a glance:

| Quantity | Value |
| --- | --- |
| Images | 11,616 |
| Lesions | 2,765 (2,005 MN, 760 non-MN) |
| Patients | 2,344 (1,220 male, 1,124 female) |
| Age, years (mean +/- SD, median, range) | 4.96 +/- 3.67, 5, 0-17 |
| Train split | 8,066 images / 1,932 lesions / 1,636 patients |
| Validation split | 1,771 images / 414 lesions / 348 patients |
| Test split | 1,779 images / 419 lesions / 360 patients |

Split membership is defined by the `split` column of `metadata.csv`; it is
stratified so that a lesion and all of its images stay in the same split.

## Reproducing the cohort characteristics table (Table 3)

Requirements: Python 3.9 or newer with `pandas` (tested with pandas 2.x).

Run from the repository root:

```bash
python datastatic/table3_from_metadata.py
```

The script reads `metadata.csv` next to the `datastatic/` directory, prints the
table to standard output and rewrites `datastatic/Table3_from_metadata.csv`.
It exits with an error if `metadata.csv` is missing. No other input is needed and
the result is deterministic, so the printed counts can be compared directly with
the manuscript table.

## Statistical results

Output of the command above. Counts and percentages are identical to Table 3 of
the manuscript.

```text
         Category          Nevi         NMN          NS          BN   Other-MN          CALM          NO          PS         Fre Other-non-MN        Total
          Patient 1522 (62.45%)  58 (2.38%)  52 (2.13%)  62 (2.54%) 24 (0.98%)  261 (10.71%) 108 (4.43%) 110 (4.51%)  48 (1.97%)  192 (7.88%)  2437 (100%)
             Male  811 (63.71%)  30 (2.36%)  24 (1.89%)  35 (2.75%) 19 (1.49%)  131 (10.29%)  48 (3.77%)  47 (3.69%)  20 (1.57%)  108 (8.48%)  1273 (100%)
           Female  711 (61.08%)  28 (2.41%)  28 (2.41%)  27 (2.32%)  5 (0.43%)  130 (11.17%)  60 (5.15%)  63 (5.41%)  28 (2.41%)   84 (7.22%)  1164 (100%)
              Age           5.7         7.4         3.5           5        5.3           3.3         2.5         2.7         8.3          2.6         4.96
  Lesion location                                                                                                                                         
            Scalp   164 (9.13%)   0 (0.00%)   2 (3.70%)   1 (1.59%)  1 (4.17%)     7 (2.43%)   1 (0.90%)   3 (2.73%)   0 (0.00%)    6 (2.96%)  185 (6.69%)
        Face/neck  333 (18.53%)   0 (0.00%) 32 (59.26%)   6 (9.52%) 9 (37.50%)  198 (68.75%) 87 (78.38%) 75 (68.18%) 47 (97.92%) 148 (72.91%) 935 (33.82%)
            Torso  413 (22.98%)   1 (1.49%)  8 (14.81%) 21 (33.33%) 3 (12.50%)   39 (13.54%)   7 (6.31%) 14 (12.73%)   1 (2.08%)   16 (7.88%) 523 (18.92%)
  Upper extremity   115 (6.40%)   0 (0.00%)   3 (5.56%) 18 (28.57%)  2 (8.33%)     4 (1.39%)   6 (5.41%)   7 (6.36%)   0 (0.00%)    8 (3.94%)  163 (5.90%)
  Lower extremity   148 (8.24%)   0 (0.00%)   5 (9.26%)   3 (4.76%) 7 (29.17%)   32 (11.11%)   5 (4.50%)   5 (4.55%)   0 (0.00%)   13 (6.40%)  218 (7.88%)
     Oral/genital    39 (2.17%)   0 (0.00%)   1 (1.85%)   0 (0.00%)  1 (4.17%)     2 (0.69%)   0 (0.00%)   0 (0.00%)   0 (0.00%)    1 (0.49%)   44 (1.59%)
      Palms/soles  585 (32.55%) 66 (98.51%)   3 (5.56%) 14 (22.22%)  1 (4.17%)     6 (2.08%)   5 (4.50%)   6 (5.45%)   0 (0.00%)   11 (5.42%) 697 (25.21%)
Other information                                                                                                                                         
       Lesion No. 1797 (64.99%)  67 (2.42%)  54 (1.95%)  63 (2.28%) 24 (0.87%)  288 (10.42%) 111 (4.01%) 110 (3.98%)  48 (1.74%)  203 (7.34%)  2765 (100%)
        Image No. 6324 (54.44%) 361 (3.11%) 283 (2.44%) 284 (2.44%) 95 (0.82%) 1417 (12.20%) 696 (5.99%) 771 (6.64%) 347 (2.99%) 1038 (8.94%) 11616 (100%)
```

Denominators printed by the script alongside the table:

```text
  images (rows)                  : 11616
  unique lesions                 : 2765
  unique patients                : 2344
  patient x diagnosis records    : 2437
  patients with >1 diagnosis     : 81
  MN lesions / non-MN lesions    : 2005 / 760
```

## Manuscript number checklist

`datastatic/verify_manuscript_numbers.py` recomputes every number quoted in the
manuscript, compares it with the value in the text or table (paragraph and table
numbers are recorded in the output), and writes the comparison to
`datastatic/manuscript_number_check.csv` and `.xlsx`:

```bash
python datastatic/verify_manuscript_numbers.py              # full checklist
python datastatic/verify_manuscript_numbers.py --group C    # one section (A-E)
python datastatic/verify_manuscript_numbers.py --item 图像总数  # one row
```

Sections: `A` cohort totals, `B` diagnostic categories and the counts in the
cohort table, `C` split sizes, `D` metadata field names, `E` repository layout and
file naming. Verdicts are `一致`, `不一致`, `无法复现` (nothing archived can prove
it) and `需补充` (the repository fixes a convention the manuscript never states).
The script exits with status 1 while any row is `不一致`, so it can be used as a
pre-submission regression test.

## Counting rules

Three conventions in the table are easy to misread, so they are stated explicitly
here and are also documented in the docstring of `datastatic/table3_from_metadata.py`.

1. The `Patient`, `Male` and `Female` rows count patient-diagnosis records, not
   patients. A child whose lesions fall into two diagnostic categories contributes
   one record to each category, which gives 2,437 records for 2,344 patients (81
   patients have more than one diagnostic category). Percentages in these rows use
   2,437, 1,273 and 1,164 as denominators.
2. Percentages in the lesion-location rows are computed within each diagnostic
   category, i.e. down a column, so they sum to 100% per category. Only the `Total`
   column of these rows uses all 2,765 lesions as the denominator.
3. The `Age` row gives the mean age in years of the patient-diagnosis records in
   each category, rounded to one decimal. The `Total` entry, 4.96, is the mean age
   of the 2,344 unique patients and is therefore not the average of the ten
   category means.

## Baseline classification results

`results_new_splits_open_ZCH_test/` contains one subdirectory per backbone
(`resnet50`, `resnet101`, `densenet121`, `densenet161`, `efficientnet_b0`,
`efficientnet_b1`, `vit_b_16`). Each subdirectory holds `<model>_test_metrics.csv`
with lesion-level and patient-level accuracy, F1, recall, specificity and AUC for
the corresponding fold, together with lesion-level and patient-level confusion
matrices (`<model>_lesion_cm.png`, `<model>_patient_cm.png`). Prediction is
binary (MN vs. non-MN), so class `0` is non-MN and class `1` is MN.

## Environment

The statistics script only needs `pandas`. The code in `lesioncls/` and
`lesionseg/` requires PyTorch and `timm`; see the scripts in those directories for
their entry points and expected data layout.
