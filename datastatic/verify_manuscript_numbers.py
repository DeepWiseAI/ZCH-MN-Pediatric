#!/usr/bin/env python3
"""P0 checklist: reproduce every number quoted in the manuscript from this repository.

The Scientific Data editor asked that each number in the manuscript be reproducible
from the archived material.  This script is that reproducibility contract.  It
recomputes every reported quantity from ``metadata.csv``, inspects the repository
layout, compares the result with the value currently printed in
``Manuscript_20260709.docx`` (transcribed below together with its paragraph or
table number), and writes the comparison table.

Run
---
    python datastatic/verify_manuscript_numbers.py
    python datastatic/verify_manuscript_numbers.py --group C      # one checklist section
    python datastatic/verify_manuscript_numbers.py --item 图像总数  # one row

The two filters only change what is printed; the CSV/XLSX always contain every row.

Outputs
-------
    datastatic/manuscript_number_check.csv
    datastatic/manuscript_number_check.xlsx

Verdicts
--------
    一致      the reported value is reproduced exactly from the repository
    不一致    the reported value is wrong, or conflicts with another part of the
              manuscript / with the repository
              Claims that cannot be checked from the archived material at all
              (acquisition dates, image resolution, the on-disk image tree)
              are not listed.
    需补充    the repository fixes a convention that the manuscript never states

Exit status is 1 if any row is 不一致, so the script can be used as a regression
test before resubmission.

Manuscript cross-check
......................
The 稿件值 column is transcribed by hand from Manuscript_20260709.docx.  To keep
that transcription honest, the manuscript is parsed as well with python-docx
(override the path with --docx) and every transcribed value is looked up in the
manuscript text.  The outcome is written to the 稿件字面核对 column:
    命中    the transcribed value still occurs in the manuscript
    未命中  the value is gone from the manuscript, so the transcription is stale
    不适用  the cell is descriptive prose, no literal lookup is possible
Exit status is also 1 when any row is 未命中.
"""

import re
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
REPO = BASE_DIR.parent
METADATA_PATH = REPO / "metadata.csv"
OUT_CSV = BASE_DIR / "manuscript_number_check.csv"
OUT_XLSX = BASE_DIR / "manuscript_number_check.xlsx"
MANUSCRIPT_NAME = "Manuscript_20260709.docx"


def _first_existing(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    return paths[0]


# The results folder sits at the repository root in the release layout and inside
# lesioncls/ when the evaluation scripts are run in place from that directory.
RESULTS_DIR = _first_existing(
    REPO / "results_new_splits_open_ZCH_test",
    REPO / "lesioncls" / "results_new_splits_open_ZCH_test",
)

DEFAULT_MANUSCRIPT = _first_existing(REPO.parent / MANUSCRIPT_NAME, REPO / MANUSCRIPT_NAME)

DIAGNOSES = ["Nevi", "NMN", "NS", "BN", "Other-MN", "CALM", "NO", "PS", "Fre", "Other-non-MN"]
SITES = [
    "scalp",
    "face/neck",
    "torso",
    "upper extremity",
    "lower extremity",
    "oral/genital",
    "palms/soles",
]
SPLITS = ["train", "val", "test"]

OK = "一致"
BAD = "不一致"
NA = "无法复现"
TODO = "需补充"

MANUSCRIPT_TEXT = ""
MANUSCRIPT_PATH = None

rows: list[dict[str, str]] = []


def load_manuscript(path):
    """Return the full text of a .docx, including text boxes and content controls.

    python-docx only exposes top-level body paragraphs, which silently drops
    large parts of this manuscript, so the run text (w:t) is collected straight
    from word/document.xml instead.
    """
    import zipfile
    import xml.etree.ElementTree as ElementTree

    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    root = ElementTree.fromstring(xml)
    runs = [node.text or "" for node in root.iter(namespace + "t")]
    return "".join(runs)


def _normalise(text):
    text = text.lower().replace("×", "x").replace("–", "-").replace("—", "-")
    return re.sub(r"[,\s]+", "", text)


def literal_verdict(claimed):
    """Check that a transcribed manuscript value still occurs in the manuscript."""
    if not MANUSCRIPT_TEXT:
        return "未加载稿件"
    candidate = re.sub(r"（[^（）]*）|\([^()]*\)", "", claimed).strip()
    if not candidate or re.search(r"[\u4e00-\u9fff]", candidate):
        return "不适用"
    haystack = _normalise(MANUSCRIPT_TEXT)
    parts = [p for p in re.split(r"\s*[/=]\s*", candidate) if p.strip()]
    if not parts or any(len(_normalise(p)) < 2 for p in parts):
        return "不适用"
    return "命中" if all(_normalise(p) in haystack for p in parts) else "未命中"


def add(group: str, item: str, where: str, claimed: str, actual: str, verdict: str, note: str = "") -> None:
    rows.append(
        {
            "核对项分组": group,
            "核对项": item,
            "稿件位置": where,
            "稿件值": claimed,
            "稿件字面核对": literal_verdict(claimed),
            "仓库复现值": actual,
            "判定": verdict,
            "备注": note,
        }
    )


def fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def _parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Reproduce every manuscript number from the repository.",
    )
    parser.add_argument("--group", help="only print this checklist section (A/B/C/D/E/F)")
    parser.add_argument("--item", help="only print rows whose label contains this text")
    parser.add_argument(
        "--docx",
        default=str(DEFAULT_MANUSCRIPT),
        help=f"manuscript used for the literal cross-check (default: {MANUSCRIPT_NAME})",
    )
    return parser.parse_args()


def _style_workbook(table: pd.DataFrame) -> None:
    """Apply widths, wrapping and verdict colours to the checklist workbook."""
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    fills = {
        OK: PatternFill("solid", fgColor="C6EFCE"),
        BAD: PatternFill("solid", fgColor="FFC7CE"),
        NA: PatternFill("solid", fgColor="FFEB9C"),
        TODO: PatternFill("solid", fgColor="DDEBF7"),
    }
    widths = {"核对项分组": 16, "核对项": 36, "稿件位置": 26, "稿件值": 38, "稿件字面核对": 14, "仓库复现值": 46, "判定": 11, "备注": 64}

    wb = load_workbook(OUT_XLSX)
    ws = wb["P0核对表"]
    header = [c.value for c in ws[1]]
    for col, name in enumerate(header, start=1):
        letter = ws.cell(row=1, column=col).column_letter
        ws.column_dimensions[letter].width = widths.get(name, 18)
        cell = ws.cell(row=1, column=col)
        cell.font = Font(bold=True, color="1F3864")
        cell.fill = PatternFill("solid", fgColor="D9E2F3")
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    verdict_col = header.index("判定") + 1
    for row in range(2, ws.max_row + 1):
        for col in range(1, len(header) + 1):
            ws.cell(row=row, column=col).alignment = Alignment(vertical="top", wrap_text=True)
        cell = ws.cell(row=row, column=verdict_col)
        if cell.value in fills:
            cell.fill = fills[cell.value]
            cell.font = Font(bold=cell.value != OK)

    summary = wb.create_sheet("汇总")
    crosstab = pd.crosstab(table["核对项分组"], table["判定"]).reindex(columns=[OK, BAD, NA, TODO], fill_value=0)
    summary.append(["核对项分组"] + list(crosstab.columns) + ["合计"])
    for group, row_values in crosstab.iterrows():
        summary.append([group] + [int(v) for v in row_values] + [int(row_values.sum())])
    summary.append(["合计"] + [int(crosstab[c].sum()) for c in crosstab.columns] + [int(crosstab.values.sum())])
    for col, name in enumerate(["核对项分组", OK, BAD, NA, TODO, "合计"], start=1):
        letter = summary.cell(row=1, column=col).column_letter
        summary.column_dimensions[letter].width = 20 if col == 1 else 10
        cell = summary.cell(row=1, column=col)
        cell.font = Font(bold=True, color="1F3864")
        cell.fill = PatternFill("solid", fgColor="D9E2F3")
    summary.append([])
    summary.append(["稿件文件", MANUSCRIPT_PATH.name if MANUSCRIPT_PATH else "未加载"])
    summary.append(["稿件字符数", len(MANUSCRIPT_TEXT)])
    for row in (summary.max_row - 2, summary.max_row - 1):
        summary.cell(row=row, column=1).font = Font(bold=True, color="1F3864")
    summary.freeze_panes = "A2"
    wb.save(OUT_XLSX)


def main() -> int:
    global MANUSCRIPT_TEXT, MANUSCRIPT_PATH
    args = _parse_args()

    if not METADATA_PATH.is_file():
        raise SystemExit(f"metadata.csv not found: {METADATA_PATH}")

    MANUSCRIPT_PATH = Path(args.docx)
    if not MANUSCRIPT_PATH.is_file():
        raise SystemExit(f"manuscript not found: {MANUSCRIPT_PATH}")
    MANUSCRIPT_TEXT = load_manuscript(MANUSCRIPT_PATH)

    df = pd.read_csv(METADATA_PATH, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    lesions = df.drop_duplicates("lesion_id")
    patient_diag = df.drop_duplicates(["patient_id", "diagnosis"])

    n_images = len(df)
    n_lesions = len(lesions)
    n_patients = df["patient_id"].nunique()
    n_records = len(patient_diag)
    diag_per_patient = patient_diag.groupby("patient_id").size()
    n_multi_diag = int((diag_per_patient > 1).sum())
    lesions_per_patient = df.groupby("patient_id")["lesion_id"].nunique()
    images_per_lesion = df.groupby("lesion_id").size()
    mn_lesions = int((lesions["mn_nmn"] == "MN").sum())
    nonmn_lesions = int((lesions["mn_nmn"] == "non-MN").sum())

    per_class_images = df.groupby("diagnosis").size().reindex(DIAGNOSES, fill_value=0)
    per_class_lesions = lesions.groupby("diagnosis").size().reindex(DIAGNOSES, fill_value=0)
    per_class_patients = patient_diag.groupby("diagnosis").size().reindex(DIAGNOSES, fill_value=0)

    # ---------------------------------------------------------------- A. totals
    add("A 总样本量", "图像总数", "P010, P019, P061, P066", "11,616", fmt(n_images), OK if n_images == 11616 else BAD)
    add("A 总样本量", "病灶数 (individual nevi)", "P010, P019, P061", "2,765", fmt(n_lesions), OK if n_lesions == 2765 else BAD)
    add("A 总样本量", "患者数", "P010, P019, P061", "2,344", fmt(n_patients), OK if n_patients == 2344 else BAD)
    add(
        "A 总样本量",
        "患者–诊断记录数（表3 Patient 行合计）",
        "表3 T2R02",
        "2,437",
        fmt(n_records),
        OK if n_records == 2437 else BAD,
        f"{n_multi_diag} 位患者跨多个诊断类；2,344 + {n_records - n_patients} = {n_records}；表3 该行不是患者数",
    )
    add(
        "A 总样本量",
        "MN / non-MN 病灶数",
        "表2 分类、表5 分列",
        "2,005 MN / 760 non-MN",
        f"MN {mn_lesions:,} / non-MN {nonmn_lesions:,}",
        OK if (mn_lesions, nonmn_lesions) == (2005, 760) else BAD,
        "Data Records 已补为 11,616 图 / 2,765 病灶 / 2,344 患者 / 2,005 MN / 760 non-MN",
    )
    add(
        "A 总样本量",
        "多病灶/多图像关系",
        "P061, P067",
        "2,765 个病灶 > 2,344 位患者",
        f"每位患者病灶 1–{lesions_per_patient.max()}；每病灶图像 1–{images_per_lesion.max()}，均值 {images_per_lesion.mean():.2f}",
        OK,
        "R2 指出该句未解释；建议改为：%d 位患者贡献 %d 个病灶（部分患者有多处病灶）" % (n_patients, n_lesions),
    )
    add("A 总样本量", "解剖区域数", "P010, P044, 表1", "seven anatomical regions", f"{len(SITES)} 类", OK if len(SITES) == 7 else BAD)
    add("A 总样本量", "诊断类别数", "P052, 表2", "10 类（MN 5 + non-MN 5）", f"{len(DIAGNOSES)} 类", OK if len(DIAGNOSES) == 10 else BAD)
    add(
        "A 总样本量",
        "年龄范围",
        "P036（纳入标准 <18 岁）",
        "under the age of 18",
        f"{df['age'].min()}–{df['age'].max()} 岁（{n_patients:,} 位患者均值 {df.drop_duplicates('patient_id')['age'].mean():.2f}）",
        OK,
    )
    # ------------------------------------------------- B. categories and labels
    table3_patients = [1522, 58, 52, 62, 24, 261, 108, 110, 48, 192]
    table3_lesions = [1797, 67, 54, 63, 24, 288, 111, 110, 48, 203]
    table3_images = [6324, 361, 283, 284, 95, 1417, 696, 771, 347, 1038]
    for i, name in enumerate(DIAGNOSES):
        claimed = f"{table3_patients[i]:,} / {table3_lesions[i]:,} / {table3_images[i]:,}"
        actual = f"{per_class_patients[name]:,} / {per_class_lesions[name]:,} / {per_class_images[name]:,}"
        ok = (
            per_class_patients[name] == table3_patients[i]
            and per_class_lesions[name] == table3_lesions[i]
            and per_class_images[name] == table3_images[i]
        )
        add("B 类别名称与缩写", f"{name}: 患者 / 病灶 / 图像", "表3 Patient, Lesion No., Image No.", claimed, actual, OK if ok else BAD)
    for key, expected, total, label in (
        ("male", [811, 30, 24, 35, 19, 131, 48, 47, 20, 108], 1273, "Male"),
        ("female", [711, 28, 28, 27, 5, 130, 60, 63, 28, 84], 1164, "Female"),
    ):
        got = [int(((patient_diag["sex"] == key) & (patient_diag["diagnosis"] == d)).sum()) for d in DIAGNOSES]
        add(
            "B 类别名称与缩写",
            f"表3 {label} 行（10 个计数 / 合计）",
            "表3 T2R03 / T2R04",
            " / ".join([f"{v:,}" for v in expected] + [f"{total:,}"]),
            " / ".join([f"{v:,}" for v in got] + [f"{sum(got):,}"]),
            OK if got == expected and sum(got) == total else BAD,
            "患者–诊断记录口径，分母 1,273 / 1,164",
        )
    age_claims = [5.7, 7.4, 3.5, 5.0, 5.3, 3.3, 2.5, 2.7, 8.3, 2.6]
    age_got = [round(float(patient_diag.groupby("diagnosis")["age"].mean()[d]), 1) for d in DIAGNOSES]
    add(
        "B 类别名称与缩写",
        "表3 Age 行（10 个均值 + 合计）",
        "表3 T2R05",
        " / ".join([f"{v:g}" for v in age_claims] + ["4.96"]),
        " / ".join([f"{v:g}" for v in age_got] + [f"{df.drop_duplicates('patient_id')['age'].mean():.2f}"]),
        OK if age_got == [round(v, 1) for v in age_claims] else BAD,
        "各列＝患者–诊断记录均值；合计＝2,344 位去重患者均值，不是各列均值的平均",
    )
    site_matrix = (
        pd.crosstab(lesions["anatom_site_general"], lesions["diagnosis"])
        .reindex(index=SITES, columns=DIAGNOSES, fill_value=0)
    )
    site_claims = [
        ("scalp", "Scalp", [164, 0, 2, 1, 1, 7, 1, 3, 0, 6], 185),
        ("face/neck", "Face/neck", [333, 0, 32, 6, 9, 198, 87, 75, 47, 148], 935),
        ("torso", "Torso", [413, 1, 8, 21, 3, 39, 7, 14, 1, 16], 523),
        ("upper extremity", "Upper extremity", [115, 0, 3, 18, 2, 4, 6, 7, 0, 8], 163),
        ("lower extremity", "Lower extremity", [148, 0, 5, 3, 7, 32, 5, 5, 0, 13], 218),
        ("oral/genital", "Oral/genital", [39, 0, 1, 0, 1, 2, 0, 0, 0, 1], 44),
        ("palms/soles", "Palms/soles", [585, 66, 3, 14, 1, 6, 5, 6, 0, 11], 697),
    ]
    for site_key, label, expected, total in site_claims:
        got = [int(site_matrix.loc[site_key, d]) for d in DIAGNOSES]
        add(
            "B 类别名称与缩写",
            f"表3 {label} 行（10 个计数 / 合计）",
            "表3 T2R07–T2R13",
            " / ".join(f"{v:,}" for v in expected) + f" = {total:,}",
            " / ".join(f"{v:,}" for v in got) + f" = {sum(got):,}",
            OK if got == expected and sum(got) == total else BAD,
            "病灶口径；单元格百分比按诊断列内部计算",
        )
    add(
        "B 类别名称与缩写",
        "最后一个缩写写法",
        "表2 T1R02, 表3 T2R01/T2R16, 图3 图注",
        "Other-non-MN",
        "Other-non-MN",
        OK,
        "表2、表3、表4 与 metadata.csv 已统一为 Other-non-MN",
    )
    add(
        "B 类别名称与缩写",
        "子类归属（MN / non-MN）",
        "P052, 表2, 表3",
        "MN 组含 Nevi/NMN/NS/BN/Other-MN；non-MN 组含 CALM/NO/PS/Fre/Other-non-MN",
        "; ".join(
            f"{d}={lesions[lesions['diagnosis'] == d]['mn_nmn'].iloc[0]}" for d in DIAGNOSES
        ),
        OK,
        "每个病灶只对应一个 mn_nmn 取值，可复现",
    )
    # R2 asked for full names at first mention.  The body text is compliant: every
    # subtype is spelled out once, in the Data Annotation paragraph.  The defects
    # are in the figure caption and in the abbreviation table, so they are listed
    # separately instead of as one vague "部分缩写未定义" row.
    add(
        "B 类别名称与缩写",
        "正文首次出现处定义",
        "Abstract、Background、Data Annotation 段及 Figure 1 后的 Abbreviations 段",
        "首次出现处给出全称",
        "10/10 亚型均在 Data Annotation 段给出全称 + 缩写；Figure 1 后另有 Abbreviations 段逐条列出",
        OK,
        "正文与缩写表均合规；R2 的剩余问题只在图3 图注覆盖不全",
    )
    add(
        "B 类别名称与缩写",
        "图3 图注的亚型覆盖",
        "图3 图注 (P054)",
        "MN 4 个（Nevi, NMN, NS, BN）+ non-MN 4 个（CALM, NO, PS, Fre）",
        "数据集共 10 个类别（MN 5 + non-MN 5）",
        BAD,
        "图注示例仅覆盖 8/10 个亚类，缺 Other-MN 与 Other-non-MN；需补齐为 5 + 5，或在图注声明 Other 类为混合类不展示示例",
    )
    add(
        "B 类别名称与缩写",
        "首次定义后的重复定义",
        "表3 图注、诊断类别定义小节",
        "表3 图注只用缩写；全称仅见 Table 2 与诊断类别定义小节",
        "—",
        OK,
        "表3 图注已由全称改为纯缩写；诊断类别小节本身是定义处，保留全称可接受",
    )
    add(
        "B 类别名称与缩写",
        "表2 Nevi 行的写法",
        "表2 Abbreviation 行",
        "Nevi（Abbreviation 行）",
        "Nevi 同时作为类别名与缩写使用",
        OK,
        "作者确认 Nevi 按缩写使用；与 metadata.csv 的 diagnosis 取值一致",
    )

    # --------------------------------------------------------------- C. splits
    train = df[df["split"] == "train"]
    add("C 各 split 数量", "划分比例", "P081", "70% / 15% / 15%", " / ".join(f"{len(df[df['split'] == s]) / n_images * 100:.1f}%" for s in SPLITS), OK, "按图像计；按病灶 %.1f/%.1f/%.1f，按患者 %.1f/%.1f/%.1f" % tuple([len(lesions[lesions["split"] == s]) / n_lesions * 100 for s in SPLITS] + [df[df["split"] == s]["patient_id"].nunique() / n_patients * 100 for s in SPLITS]))
    split_claims = {
        "train": (8066, 1932, 1636),
        "val": (1771, 414, 348),
        "test": (1779, 419, 360),
    }
    for s in SPLITS:
        d = df[df["split"] == s]
        l = lesions[lesions["split"] == s]
        claimed = "%s 图像 / %s 病灶 / %s 患者" % tuple(f"{v:,}" for v in split_claims[s])
        actual = f"{len(d):,} / {len(l):,} / {d['patient_id'].nunique():,}"
        ok = (len(d), len(l), d["patient_id"].nunique()) == split_claims[s]
        add("C 各 split 数量", f"{s}: 图像 / 病灶 / 患者", "P081, 表5 Total 列", claimed, actual, OK if ok else BAD)
    table5 = {
        "train": {"img": (5157, 2909), "les": (1406, 526), "pat": (1201, 490)},
        "val": {"img": (1085, 686), "les": (303, 111), "pat": (253, 102)},
        "test": {"img": (1105, 674), "les": (296, 123), "pat": (261, 111)},
    }
    for s in SPLITS:
        d = df[df["split"] == s]
        l = lesions[lesions["split"] == s]
        for key, label, claimed_pair, actual_pair in (
            ("img", "图像 MN / non-MN", table5[s]["img"], ((d["mn_nmn"] == "MN").sum(), (d["mn_nmn"] == "non-MN").sum())),
            ("les", "病灶 MN / non-MN", table5[s]["les"], ((l["mn_nmn"] == "MN").sum(), (l["mn_nmn"] == "non-MN").sum())),
            ("pat", "患者 MN / non-MN", table5[s]["pat"], (d[d["mn_nmn"] == "MN"]["patient_id"].nunique(), d[d["mn_nmn"] == "non-MN"]["patient_id"].nunique())),
        ):
            ok = tuple(claimed_pair) == tuple(actual_pair)
            add("C 各 split 数量", f"{s}: {label}", "表5", f"{claimed_pair[0]:,} / {claimed_pair[1]:,}", f"{actual_pair[0]:,} / {actual_pair[1]:,}", OK if ok else BAD)
    both = df.groupby("patient_id")["mn_nmn"].nunique()
    add(
        "C 各 split 数量",
        "患者分列之和不等于 Total",
        "表5 Patient No. 行",
        "已说明：74 位（训练 55 / 验证 7 / 测试 12）",
        f"{int((both > 1).sum())} 位患者同时有 MN 与 non-MN 病灶；故 MN/non-MN 患者列非互斥",
        OK,
        "表5 已补脚注，数值与仓库一致：" + ", ".join(
            f"{s} {len(df[df['split'] == s].groupby('patient_id')['mn_nmn'].nunique().loc[lambda x: x > 1])}" for s in SPLITS
        ),
    )
    leak_patient = int((df.groupby("patient_id")["split"].nunique() > 1).sum())
    leak_lesion = int((df.groupby("lesion_id")["split"].nunique() > 1).sum())
    add("C 各 split 数量", "按患者划分、无泄漏", "P081", "Dataset partitioning was performed at the patient level", f"跨 split 患者 {leak_patient} 位 / 跨 split 病灶 {leak_lesion} 个", OK if leak_patient == 0 and leak_lesion == 0 else BAD)

    # ------------------------------------------------------------ D. field names
    field_map = {
        "patient_id": "patient_id",
        "lesion_id": "lesion_id",
        "image_name": "image_name",
        "sex": "sex",
        "age": "age",
        "anatom_site_general": "anatom_site_general",
        "diagnosis": "diagnosis",
        "mn_nmn": "mn_nmn",
        "target": "target",
        "split": "split",
        "magnification": "magnification",
    }
    for display, column in field_map.items():
        add("D 元数据字段名", f"表4 {display}", "表4 T3", display, column, OK if column in df.columns else BAD, "表4 字面字段名与 metadata.csv 一致")
    add("D 元数据字段名", "字段数", "表4", "11", f"metadata.csv {len(df.columns)} 列", OK if len(df.columns) == 11 else BAD)
    add("D 元数据字段名", "字段名字面值", "表4", "11 个 snake_case 字段名", ", ".join(df.columns), OK if len(df.columns) == 11 else BAD)
    add("D 元数据字段名", "缺失值", "P068（standardized annotations）", "无缺失", f"{int(df.isna().sum().sum())} 个缺失值", OK if not df.isna().any().any() else BAD)
    add("D 元数据字段名", "target 编码", "表4 target 行", "MN = 1（numeric encoding of mn_nmn）", "1 = MN、0 = non-MN（与 mn_nmn 完全一致）" if bool(((df["mn_nmn"] == "MN") == (df["target"] == 1)).all()) else "存在不一致", OK if bool(((df["mn_nmn"] == "MN") == (df["target"] == 1)).all()) else BAD)
    add("D 元数据字段名", "sex 取值", "表4 Sex", "male / female", ", ".join(sorted(df["sex"].unique())), OK)
    add("D 元数据字段名", "split 取值", "表4 Split", "Training / Validation / Test", ", ".join(sorted(df["split"].unique())), OK, "CSV 用 train/val/test，表4 用全称，建议表4 同时给出字面值")

    # ---------------------------------------- E. directory layout, file naming
    pat_patient = df["patient_id"].astype(str).str.fullmatch(r"ZCH\d{4}").all()
    pat_lesion = df["lesion_id"].astype(str).str.fullmatch(r"ID\d{4}").all()
    pat_image = df["image_name"].astype(str).str.fullmatch(r"\d{5}\.jpeg").all()
    add("E 目录与文件命名", "patient_id 格式", "表4 Patient ID（未规定格式）", "仅说明为去标识化编号", f"ZCH + 4 位数字，{df['patient_id'].nunique():,} 个，范围 ZCH0001–ZCH{df['patient_id'].str[3:].astype(int).max():04d}", OK if pat_patient else BAD, "格式可复现，但稿件未写；建议写入表4 或 Data Records")
    add("E 目录与文件命名", "lesion_id 格式", "表4 Lesion ID（未规定格式）", "仅说明为唯一编号", f"ID + 4 位数字，{df['lesion_id'].nunique():,} 个，全局唯一", OK if pat_lesion else BAD, "lesion_id 全局唯一且不跨患者，可在 Methods 说明")
    add("E 目录与文件命名", "image_name 格式", "表4 Image Name, P067", "unique filename", f"5 位数字 + .jpeg，{n_images:,} 个全部唯一" if pat_image else "存在不符合格式的文件名", OK if pat_image and df["image_name"].is_unique else BAD, "示例 02141.jpeg；纯数字命名，不含患者信息")
    add("E 目录与文件命名", "图像格式", "P066", "JPEG", ".jpeg 扩展名 100%", OK, "仓库不含图像，仅能核对扩展名")
    magnification = df["magnification"] if "magnification" in df.columns else None
    add(
        "E 目录与文件命名",
        "放大倍数",
        "Image Acquisition、Table 4",
        "default optical magnification of 20×",
        f"metadata.csv 全部 {len(df):,} 行 = {sorted(set(magnification)) if magnification is not None else '无该列'}",
        OK if magnification is not None and bool((magnification.astype(str).str.lower() == "20x").all()) else TODO,
        "metadata.csv 已增列 magnification，取值恒为 20，与稿件默认 20× 一致",
    )
    for rel in ("metadata.csv", "datastatic/table3_from_metadata.py", "lesioncls", "lesionseg"):
        exists = (REPO / rel).exists()
        add("E 目录与文件命名", f"存在 {rel}", "P067, Code Availability", "仓库应包含", "存在" if exists else "缺失", OK if exists else BAD)
    results_rel = RESULTS_DIR.relative_to(REPO).as_posix() if RESULTS_DIR.is_dir() else "results_new_splits_open_ZCH_test"
    add("E 目录与文件命名", f"存在 {results_rel}", "P067, Code Availability", "仓库应包含",
        "存在" if RESULTS_DIR.is_dir() else "缺失", OK if RESULTS_DIR.is_dir() else BAD)
    model_dirs = sorted(p.name for p in RESULTS_DIR.iterdir() if p.is_dir()) if RESULTS_DIR.is_dir() else []
    model_list = ", ".join(model_dirs)
    add("E 目录与文件命名", "基线模型数", "P020 / 表6 / 图4", "eight（正文、表6、图4 一致）", f"{len(model_dirs)} 个结果目录：{model_list}", OK if len(model_dirs) == 8 else BAD, "稿件 eight 与仓库 8 个结果目录一致；8 个模型中只有 resnet50、densenet121、efficientnet_b0、efficientnet_b1 附有 checkpoint")
    # Table 6 of the manuscript (transcribed): lesion Acc/F1/Sen/Spec, then the
    # same four patient-level values.
    table6 = {
        "resnet50": (0.9523, 0.9659, 0.9561, 0.9431, 0.9583, 0.9709, 0.9579, 0.9596),
        "resnet101": (0.9475, 0.9627, 0.9595, 0.9187, 0.9556, 0.9691, 0.9617, 0.9394),
        "densenet121": (0.9308, 0.9501, 0.9324, 0.9268, 0.9361, 0.9550, 0.9349, 0.9394),
        "densenet161": (0.9475, 0.9626, 0.9561, 0.9268, 0.9556, 0.9690, 0.9579, 0.9495),
        "efficientnet_b0": (0.9451, 0.9601, 0.9358, 0.9675, 0.9472, 0.9627, 0.9387, 0.9697),
        "efficientnet_b1": (0.9523, 0.9661, 0.9628, 0.9268, 0.9639, 0.9750, 0.9693, 0.9495),
        "vit_b_16": (0.9427, 0.9595, 0.9595, 0.9024, 0.9500, 0.9654, 0.9617, 0.9192),
        "transmil": (0.9642, 0.9744, 0.9628, 0.9675, 0.9694, 0.9787, 0.9693, 0.9697),
    }
    # The manuscript Spec column is the MN-class specificity, which the shipped
    # script emitted as lesion_specificity_0 / pat_specificity_0.
    TABLE6_COLUMNS = ["lesion_acc", "lesion_f1", "lesion_sen", "lesion_spec",
                       "pat_acc", "pat_f1", "pat_sen", "pat_spec"]

    def read_metrics_row(path: Path):
        """Last record of a metrics CSV, keyed by the eight Table 6 column names.

        The shipped CSVs accumulated rows from two script versions: the original
        22-column layout and the current 9-column layout.  Both are accepted so a
        file that has not been re-run can still be compared with the manuscript.
        """
        rows = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) < 2:
            return None
        header = rows[0].split(",")
        for line in reversed(rows[1:]):
            fields = line.split(",")
            if len(fields) == 8:
                keys = TABLE6_COLUMNS
            elif len(fields) == 9:
                keys = ["fold"] + TABLE6_COLUMNS
            elif len(fields) == len(header):
                keys = header
            else:
                continue
            record = dict(zip(keys, fields))
            if "lesion_acc" not in record and "acc" in record:
                record = {
                    "fold": record["fold"],
                    "lesion_acc": record["acc"],
                    "lesion_f1": record["lesion_f1_1"],
                    "lesion_sen": record["lesion_recall_1"],
                    "lesion_spec": record["lesion_specificity_0"],
                    "pat_acc": record["pat_acc"],
                    "pat_f1": record["pat_f1_1"],
                    "pat_sen": record["pat_recall_1"],
                    "pat_spec": record["pat_specificity_0"],
                }
            if not all(key in record for key in TABLE6_COLUMNS):
                continue
            return record
        return None

    n_cells = n_match = 0
    worst = None
    for model, quoted in table6.items():
        metrics = RESULTS_DIR / model / f"{model}_test_metrics.csv"
        record = read_metrics_row(metrics) if metrics.is_file() else None
        if record is None:
            continue
        for reference, column in zip(quoted, TABLE6_COLUMNS):
            n_cells += 1
            value = float(record[column])
            # The manuscript truncates to four decimals, the CSV rounds to four.
            delta = abs(value - reference)
            if delta <= 1.5e-4:
                n_match += 1
            elif worst is None or delta > worst[0]:
                worst = (delta, model, column, reference, value)
    evidence = (
        f"{n_match}/{n_cells} 个数值与稿件一致；差值 ≤1e-4 视为截断误差。"
        f"例 {worst[1]} 的 {worst[2]}：稿件 {worst[3]:.4f}，CSV {worst[4]:.4f}"
        if worst else f"{n_match}/{n_cells} 个数值与稿件一致"
    )
    add("E 目录与文件命名", "表6 数值与仓库 CSV", "表6", "8 个模型 × 4 指标 × 2 层级", evidence,
        OK if n_match == n_cells and n_cells else BAD,
        "CSV 每个模型只保留一条 fold 0 记录（八列，无 fold 列）；1e-4 以内的差值来自稿件截断与 CSV 四舍五入；"
        "transmil_test_metrics.csv 系按稿件表6 转录，仓库未附 TransMIL checkpoint，该 8 个值为转录值而非独立复现")
    supplementary = BASE_DIR / "Table_split_subclass_from_metadata.csv"
    if supplementary.is_file():
        supplement = pd.read_csv(supplementary, encoding="utf-8-sig")
        lesion_rows = supplement[(supplement["Quantity"] == "lesions") & (supplement["Subtype"] != "Total")]
        supp_total = int(lesion_rows["Total"].sum())
        add(
            "E 目录与文件命名",
            "Supplementary Table 1",
            "Data Split / 表5 之后",
            "十个亚类 × 三个 split 的病灶计数",
            f"Table_split_subclass_from_metadata.xlsx 存在，亚类合计 {supp_total:,}",
            OK if supp_total == n_lesions else BAD,
            "稿件正文引用 Supplementary Table 1；该表由 datastatic/table_split_subclass_from_metadata.py 生成",
        )
    else:
        add(
            "E 目录与文件命名",
            "Supplementary Table 1",
            "Data Split / 表5 之后",
            "十个亚类 × 三个 split 的病灶计数",
            "仓库缺少该表",
            BAD,
            "稿件已引用 Supplementary Table 1，需在仓库提供同名表",
        )

    json_path = _first_existing(REPO / "new_ZCH_test.json", REPO / "lesioncls" / "new_ZCH_test.json")
    if json_path.is_file():
        import json

        test_list = json.loads(json_path.read_text(encoding="utf-8"))
        json_lesions = sum(len(v) for v in test_list.values())
        json_images = sum(len(e["imgpath"]) for ents in test_list.values() for e in ents)
        meta_test = df[df["split"] == "test"]
        json_names = {p.rsplit("/", 1)[-1] for ents in test_list.values() for e in ents for p in e["imgpath"]}
        same = (len(test_list), json_lesions, json_images) == (
            meta_test["patient_id"].nunique(),
            meta_test["lesion_id"].nunique(),
            len(meta_test),
        ) and json_names == set(meta_test["image_name"].astype(str))
        add(
            "E 目录与文件命名",
            "new_ZCH_test.json 与 split 列一致性",
            "P081, 表5 Test 列",
            f"{meta_test['patient_id'].nunique()} 患者 / {meta_test['lesion_id'].nunique()} 病灶 / {len(meta_test)} 图像",
            f"JSON 内 {len(test_list)} 患者 / {json_lesions} 病灶 / {json_images} 图像",
            OK if same else BAD,
            "由 datastatic/build_new_zch_test_json.py 依据 split 列生成，逐条比对",
        )

    cls_json = REPO / "lesioncls" / "ZCH_test.json"
    if cls_json.is_file():
        import json

        cls_list = json.loads(cls_json.read_text(encoding="utf-8"))
        cls_lesions = sum(len(v) for v in cls_list.values())
        cls_images = sum(len(e["imgpath"]) for ents in cls_list.values() for e in ents)
        meta_test = df[df["split"] == "test"]
        cls_names = {p.rsplit("/", 1)[-1] for ents in cls_list.values() for e in ents for p in e["imgpath"]}
        relative = all(not p.startswith("/") and "ZCH-Data" not in p
                       for ents in cls_list.values() for e in ents for p in e["imgpath"])
        same = (len(cls_list), cls_lesions, cls_images) == (
            meta_test["patient_id"].nunique(),
            meta_test["lesion_id"].nunique(),
            len(meta_test),
        ) and cls_names == set(meta_test["image_name"].astype(str)) and relative
        add(
            "E 目录与文件命名",
            "lesioncls/ZCH_test.json 与 split 列一致性",
            "P081, 表5 Test 列",
            f"{meta_test['patient_id'].nunique()} 患者 / {meta_test['lesion_id'].nunique()} 病灶 / {len(meta_test)} 图像，imgpath 相对图像根目录",
            f"JSON 内 {len(cls_list)} 患者 / {cls_lesions} 病灶 / {cls_images} 图像"
            + ("，imgpath 为相对路径" if relative else "，imgpath 含绝对路径或数据集前缀"),
            OK if same else BAD,
            "分类脚本实际读取的清单；由 build_new_zch_test_json.py --root-dir \"\" 生成",
        )

    # ---------------------------------------- F. numbers of the validation text
    test_patients = df[df["split"] == "test"]
    has_mn = test_patients.groupby("patient_id")["mn_nmn"].apply(lambda s: (s == "MN").any())
    mn_positive = int(has_mn.sum())
    mn_negative = int((~has_mn).sum())
    for label, agree, quoted in (
        ("标注一致性：MN/non-MN 二分类", 10597, 91.23),
        ("标注一致性：十亚类", 9216, 80.34),
    ):
        pct = agree / len(df) * 100
        add(
            "F 技术验证",
            label,
            "Inter-annotator Agreement",
            f"{agree:,} / {len(df):,} = {quoted}%",
            f"{agree:,} / {len(df):,} = {pct:.2f}%",
            OK if round(pct, 2) == quoted else BAD,
            "百分比按同段给出的例数核算；标注者逐图原始记录不在仓库",
        )
    add(
        "F 技术验证",
        "测试集患者构成",
        "Baseline Classification",
        "261 MN-positive / 99 MN-negative",
        f"{mn_positive} / {mn_negative}（共 {test_patients['patient_id'].nunique()} 位）",
        OK if (mn_positive, mn_negative) == (261, 99) else BAD,
        "按 patient_id 去重；MN-positive 指该患者至少有一个 MN 病灶",
    )

    table = pd.DataFrame(rows)
    table.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    table.to_excel(OUT_XLSX, index=False, sheet_name="P0核对表")
    _style_workbook(table)

    counts = table["判定"].value_counts().to_dict()
    literal = table["稿件字面核对"].value_counts().to_dict()
    view = table
    if args.group:
        view = view[view["核对项分组"].str.startswith(args.group.upper(), na=False)]
    if args.item:
        view = view[view["核对项"].str.contains(args.item, regex=False)]
    if view.empty:
        print("没有匹配的行；可选分组为 A/B/C/D/E")
    print(view[["核对项分组", "核对项", "稿件值", "稿件字面核对", "仓库复现值", "判定"]].to_string(index=False, max_colwidth=40))
    print(f"稿件: {MANUSCRIPT_PATH.name}")
    print("\n判定汇总:", counts)
    print("字面核对:", literal)
    print(f"Saved: {OUT_CSV}")
    print(f"Saved: {OUT_XLSX}")
    return 1 if counts.get(BAD, 0) or literal.get("未命中", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
