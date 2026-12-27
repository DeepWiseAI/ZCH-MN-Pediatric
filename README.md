# ZCH-MN-Pediatric

Metadata, cohort statistics and baseline code for the pediatric dermoscopic dataset
of melanocytic nevi and their clinical mimics described in the accompanying data
descriptor. Images and masks are not part of this repository; they are available
from the data record cited in the Data Availability statement of the manuscript.

## Contents

| Path | Description |
| --- | --- |
| `metadata.csv` | Image-level metadata of the whole cohort (11,616 images) |
| `datastatic/table3_from_metadata.py`, `Table3_from_metadata.csv` | Reproduce the cohort characteristics table (Table 3) |
| `datastatic/table5_from_metadata.py`, `Table5_from_metadata.csv` / `.xlsx` | Reproduce the split distribution (Table 5) cell by cell |
| `datastatic/verify_manuscript_numbers.py`, `manuscript_number_check.csv` / `.xlsx` | Reproduce every number quoted in the manuscript and flag mismatches |
| `datastatic/build_new_zch_test_json.py` | Rebuild the test-split lists from the `split` column of `metadata.csv` |
| `datastatic/consolidate_test_metrics.py` | Reduce the per-model metrics CSVs to the eight quantities of Table 6 |
| `lesioncls/new_ZCH_test.json` | Test split, 360 patients / 419 lesions / 1,779 images, image paths prefixed with `ZCH-Data2/` |
| `lesioncls/ZCH_test.json` | The same split with image paths relative to the image root; this is the list `test.py` reads |
| `lesioncls/` | Lesion-level (MN vs. non-MN) classification code and checkpoints |
| `lesioncls/results_new_splits_open_ZCH_test/` | Per-model test metrics and confusion matrices |
| `lesionseg/` | Lesion segmentation code, trained models and utilities |

## metadata.csv

`metadata.csv` provides standardized annotations for each dermoscopic image:
patient-level attributes (sex and age), lesion-level information (anatomical site
and clinical diagnosis), a binary target label, and the assigned partition. It has
one row per image, 11,616 rows in 10 columns, with no missing values. Table 4 of
the manuscript summarizes the fields:

| Metadata Field | Values | Description |
| --- | --- | --- |
| `patient_id` | e.g. `ZCH0001` | De-identified patient identifier (anonymized). Note: Individual patients may have multiple lesions. |
| `lesion_id` | e.g. `ID0001` | Unique identifier for each lesion. Note: Multiple images may be captured per lesion. |
| `image_name` | e.g. `02141.jpeg` | Unique filename assigned to each dermoscopic image (anonymized). |
| `sex` | `male`, `female` | Patient sex. |
| `age` | integer, 0-17 | Patient age at capture time. |
| `anatom_site_general` | `scalp`, `face/neck`, `torso`, `upper extremity`, `lower extremity`, `oral/genital`, `palms/soles` | Lesion location, anatomical site. |
| `diagnosis` | `Nevi`, `NMN`, `NS`, `BN`, `Other-MN`, `CALM`, `NO`, `PS`, `Fre`, `Other-non-MN` | Expert-assigned diagnosis. |
| `mn_nmn` | `MN`, `non-MN` | Binary label used for classification. |
| `target` | `1`, `0` | Numeric encoding of `mn_nmn` (MN = 1). |
| `split` | `train`, `val`, `test` | Data split used for the baseline experiments. |

The split is assigned per patient: a lesion and all of its images stay in one
subset and no patient appears in two subsets.

### Anatomical sites (`anatom_site_general`)

The seven regions and their sub-body areas follow Table 1 of the manuscript.

| Lesion location | Sub body part |
| --- | --- |
| `scalp` | Scalp |
| `face/neck` | Middle of the face, forehead, cheeks, jawline, in front of the ears, and auricle, excluding the conjunctiva and lip mucosa. Front neck and back. |
| `torso` | Shoulders, back, chest, and abdomen, excluding external genitalia and perineum. |
| `upper extremity` | Upper extremity, excluding palms. |
| `lower extremity` | Lower extremity, excluding toes |
| `oral/genital` | Mucosal Areas. |
| `palms/soles` | Palms of the hands and soles of the feet. |

### Diagnostic categories (`diagnosis`)

The ten categories, their full names and their abbreviations follow Table 2 of
the manuscript. `mn_nmn` groups the first five as MN and the last five as non-MN.

| Full name | Abbreviation | Class |
| --- | --- | --- |
| Nevi | `Nevi` | MN |
| Nail Matrix Nevus | `NMN` | MN |
| Nevus Spilus | `NS` | MN |
| Blue Nevus | `BN` | MN |
| Other Melanocytic Nevus | `Other-MN` | MN |
| Café-au-lait Macules | `CALM` | non-MN |
| Nevus of Ota | `NO` | non-MN |
| Pigmentation Spots | `PS` | non-MN |
| Freckles | `Fre` | non-MN |
| Other Non-Melanocytic Nevus | `Other-non-MN` | non-MN |

`Nevi` serves both as the category name and as the abbreviation of the nevi
subtype in Table 2.

## Reproducing Table 3

```bash
python datastatic/table3_from_metadata.py
```

Output, identical to Table 3 of the manuscript:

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

Three conventions of the table are easy to misread and are stated in the script
docstring as well. The `Patient`, `Male` and `Female` rows count patient-diagnosis
records rather than patients: a child with lesions in two diagnostic categories is
counted in both, which is why 2,437 exceeds 2,344, and these rows use 2,437 /
1,273 / 1,164 as denominators. Site percentages are computed within each category,
so they sum to 100% down a column. The `Age` row reports the mean age of the
patient-diagnosis records, except `Total`, which is the mean age of the 2,344
patients.

## Reproducing Table 5

```bash
python datastatic/table5_from_metadata.py
```

The script recomputes the nine numbers of Table 5 from the `split` column, writes
`datastatic/Table5_from_metadata.csv` and `.xlsx`, and exits with status 1 if a
cell disagrees with the manuscript. All 27 cells match.

| Metric | Training non-MN / MN / Total | Validation non-MN / MN / Total | Test non-MN / MN / Total |
| --- | --- | --- | --- |
| Image No. | 2,909 / 5,157 / 8,066 | 686 / 1,085 / 1,771 | 674 / 1,105 / 1,779 |
| Lesion No. | 526 / 1,406 / 1,932 | 111 / 303 / 414 | 123 / 296 / 419 |
| Patient No. | 490 / 1,201 / 1,636 | 102 / 253 / 348 | 111 / 261 / 360 |

The non-MN and MN patient columns are not mutually exclusive: a child with lesions
in both classes is counted in both columns while `Total` counts them once, which is
why 1,201 + 490 exceeds 1,636 in the training set. Table 5 should state this in a
footnote.

## Baseline classification

| File | Content |
| --- | --- |
| `test.py` | Evaluation entry point for the seven backbones |
| `test_transmil.py` | Evaluation entry point for TransMIL |
| `run_test.sh`, `run_test_transmil.sh` | Run the scripts above in sequence |
| `TransMIL.py`, `nystrom_attention.py` | TransMIL and its vendored Nystrom attention |
| `Datasets/skin_data.py`, `Datasets/skin_data_mil.py` | One averaged image vs. one bag of images per lesion |
| `ckpts_new_splites/` | `{model}_best.pth` checkpoints |
| `results_new_splits_open_ZCH_test/` | Metrics and confusion matrices |

Every command runs from `lesioncls/`. Images are cropped to the bounding box of
the lesion mask and resized to 224 x 224. The shipped script normalises with the
ImageNet constants (0.485/0.456/0.406 and 0.229/0.224/0.225); the manuscript
describes statistics computed from the training set, so one of the two has to be
updated. The
seven backbones average the images of a lesion before the forward pass; TransMIL
keeps them as a bag of instances. Patient-level metrics follow the manuscript rule:
a patient is MN when at least one lesion is predicted MN.

```bash
bash run_test.sh              # seven backbones, fold 0
bash run_test_transmil.sh     # TransMIL
```

`test.py` takes `--which_model` (the seven names), `--json_path`
(`./ZCH_test.json`), `--root_path`, `--seg_path`, `--fold` (0), `--bs` (32) and
`--device` (`cuda`); `--lr` and `--epochs` are unused. Every weight is replaced by
the checkpoint, so `weights=None` is used when the model is built.
`test_transmil.py` takes `--ckpt` (default `ckpts_new_splites/transmil_best.pth`,
which may hold the backbone and the TransMIL weights in one file) and stops if the
file is missing. Both scripts take the interpreter from `$PY` (default `python`).

`ckpts_new_splites/` ships `resnet50`, `densenet121`, `efficientnet_b0` and
`efficientnet_b1`. The `resnet101`, `densenet161` and `vit_b_16` checkpoints are not
included because of their size, and no TransMIL checkpoint is available yet, so the
manuscript result of a model cannot be re-created without the matching file.

Each run appends one row to `{model}_test_metrics.csv` and writes the two confusion
matrices. The row holds the eight quantities of Table 6, in table order:
`lesion_acc`, `lesion_f1`, `lesion_sen`, `lesion_spec`, `pat_acc`, `pat_f1`,
`pat_sen`, `pat_spec`, all with MN as the positive class and Spec = TN/(TN+FP).

Table 6 of the manuscript:

| Architecture | Lesion Acc | Lesion F1 | Lesion Sen | Lesion Spec | Patient Acc | Patient F1 | Patient Sen | Patient Spec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet50 | 0.9522 | 0.9658 | 0.9560 | 0.9431 | 0.9583 | 0.9708 | 0.9578 | 0.9595 |
| ResNet101 | 0.9474 | 0.9627 | 0.9594 | 0.9187 | 0.9556 | 0.9691 | 0.9616 | 0.9393 |
| DenseNet121 | 0.9308 | 0.9501 | 0.9324 | 0.9268 | 0.9361 | 0.9550 | 0.9349 | 0.9394 |
| DenseNet161 | 0.9475 | 0.9626 | 0.9561 | 0.9268 | 0.9556 | 0.9690 | 0.9579 | 0.9495 |
| EfficientNet-B0 | 0.9451 | 0.9601 | 0.9358 | 0.9674 | 0.9472 | 0.9626 | 0.9387 | 0.9696 |
| EfficientNet-B1 | 0.9523 | 0.9661 | 0.9627 | 0.9268 | 0.9639 | 0.9750 | 0.9692 | 0.9494 |
| ViT-B/16 | 0.9427 | 0.9595 | 0.9595 | 0.9024 | 0.9500 | 0.9653 | 0.9616 | 0.9191 |
| TransMIL | 0.9642 | 0.9744 | 0.9628 | 0.9675 | 0.9694 | 0.9787 | 0.9693 | 0.9697 |

TransMIL appears in the last row of Table 6; this repository holds neither a
TransMIL result file nor its checkpoint, so that row cannot be reproduced from the
archive.

Each file in `results_new_splits_open_ZCH_test/` holds a single fold-0 record in
the eight columns above. The 22-column layout of the earlier scripts, with its
per-class F1, recall and specificity plus AUC, has been dropped so that the CSVs
report nothing beyond Table 6; `datastatic/consolidate_test_metrics.py` reproduces
the reduction from the archived rows. The seven archived models reproduce Table 6
to within 1e-4. The patient-level Acc of `efficientnet_b0`, `efficientnet_b1` and
`vit_b_16` is the value reported in the manuscript, because no archived record of
those three runs kept the patient confusion matrix; a re-run with the matching
checkpoint replaces them with the computed numbers.

Because each run appends a row, a file written by an earlier script version is
moved aside to `{model}_test_metrics.legacy.csv` before the first row of the
current layout is written, instead of mixing rows of two different widths.

## Environment

The statistics scripts need `pandas` and `openpyxl` (Python 3.9 or newer). The
baselines need PyTorch, torchvision, scikit-learn, `einops`, `pillow`, `matplotlib`
and `seaborn`; the run scripts take the interpreter from `$PY`. `lesionseg/` needs
PyTorch and `timm`.

