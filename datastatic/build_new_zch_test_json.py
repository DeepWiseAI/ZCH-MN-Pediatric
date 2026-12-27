#!/usr/bin/env python3
"""Rebuild new_ZCH_test.json from the ``split`` column of metadata.csv.

The original file shipped with this repository was produced by an older data
export (5-digit patient ids, per-patient image numbering, 700 patients).  This
script regenerates it from the released metadata so that the test list and the
manuscript agree (360 patients / 419 lesions / 1,779 images).

Schema (unchanged, one entry per lesion under each patient id)
--------------------------------------------------------------
    {
        "<patient_id>": [
            {
                "imgpath": ["<root_dir>/<patient_id>/<image_name>", ...],
                "label": <0|1>,                     # 0 = non-MN, 1 = MN
                "sub_label": "<diagnosis>",
                "other_info": {
                    "body_part": {"<anatom_site_general>": <n images>},
                    "pat_id": "<patient_id>",
                    "icdname": "<diagnosis>",
                    "consecutive_sublist": {
                        "<lesion_id>": ["<anatom_site_general>",
                                        ["<image_name>", ...],
                                        false]
                    }
                }
            }
        ]
    }

Values that differ from the legacy file, because metadata.csv is the source of
truth: patient ids are now ZCH0001-ZCH2344 (4 digits), lesion ids are the
``lesion_id`` column (ID0001), image names are the global 5-digit names in the
``image_name`` column, the non-melanocytic catch-all is spelled
``Other-non-MN``, and the file describes the current test split (360 patients)
instead of the legacy 700-patient split.

Output is byte-stable: ``json.dumps(..., indent=4, ensure_ascii=False) + "\\n"``,
which reproduces the formatting of the original file exactly.

Run
---
    python datastatic/build_new_zch_test_json.py
    python datastatic/build_new_zch_test_json.py --root-dir ""      # imgpath relative to the split
"""

import argparse
import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
REPO = BASE_DIR.parent
DEFAULT_METADATA = REPO / "metadata.csv"
DEFAULT_OUT = REPO / "new_ZCH_test.json"
MIRROR = REPO / "lesioncls" / "new_ZCH_test.json"


def build(metadata: Path, split: str, root_dir: str) -> dict:
    df = pd.read_csv(metadata, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    part = df[df["split"] == split]
    if part.empty:
        raise SystemExit(f"no rows with split == {split!r} in {metadata}")

    lesions = part.drop_duplicates("lesion_id")
    # One lesion must map to one diagnosis, one label and one anatomical site.
    for column in ("diagnosis", "target", "mn_nmn", "anatom_site_general"):
        dup = lesions.groupby("lesion_id")[column].nunique()
        if (dup > 1).any():
            bad = dup[dup > 1].index[:5].tolist()
            raise SystemExit(f"lesion(s) with conflicting {column}: {bad}")

    images_by_lesion = {
        lesion_id: grp["image_name"].astype(str).sort_values().tolist()
        for lesion_id, grp in part.groupby("lesion_id")
    }

    data: dict[str, list[dict]] = {}
    for patient_id in sorted(part["patient_id"].unique()):
        entries = []
        sub = lesions[lesions["patient_id"] == patient_id].sort_values("lesion_id")
        for row in sub.itertuples(index=False):
            names = images_by_lesion[row.lesion_id]
            entries.append(
                {
                    "imgpath": [f"{root_dir}/{patient_id}/{name}" if root_dir else f"{patient_id}/{name}" for name in names],
                    "label": int(row.target),
                    "sub_label": row.diagnosis,
                    "other_info": {
                        "body_part": {row.anatom_site_general: len(names)},
                        "pat_id": patient_id,
                        "icdname": row.diagnosis,
                        "consecutive_sublist": {row.lesion_id: [row.anatom_site_general, names, False]},
                    },
                }
            )
        data[patient_id] = entries
    return data


def validate(data: dict, metadata: Path, split: str) -> None:
    df = pd.read_csv(metadata, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    part = df[df["split"] == split]

    expected = {
        "patients": part["patient_id"].nunique(),
        "lesions": part["lesion_id"].nunique(),
        "images": len(part),
    }
    seen_images: set[str] = set()
    n_entries = 0
    for pid, entries in data.items():
        for entry in entries:
            n_entries += 1
            assert entry["other_info"]["pat_id"] == pid
            assert entry["sub_label"] == entry["other_info"]["icdname"]
            site = entry["other_info"]["body_part"]
            assert len(site) == 1
            assert sum(site.values()) == len(entry["imgpath"])
            lesion_id, (lesion_site, names, flag) = next(iter(entry["other_info"]["consecutive_sublist"].items()))
            assert lesion_site == next(iter(site)) and flag is False
            assert names == [p.rsplit("/", 1)[1] for p in entry["imgpath"]]
            seen_images.update(names)

    actual = {"patients": len(data), "lesions": n_entries, "images": len(seen_images)}
    if actual != expected:
        raise SystemExit(f"validation failed: built {actual}, metadata says {expected}")
    if seen_images != set(part["image_name"].astype(str)):
        raise SystemExit("validation failed: image set does not match the split")

    labels = {}
    for entries in data.values():
        for entry in entries:
            labels[entry["label"]] = labels.get(entry["label"], 0) + 1
    print("validated: " + ", ".join(f"{k}={v:,}" for k, v in expected.items()) + f", label counts={labels}")


def write_json(data: dict, out: Path, mirror: Path | None) -> None:
    text = json.dumps(data, indent=4, ensure_ascii=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text.encode())} bytes)")
    if mirror is not None:
        mirror.write_text(text, encoding="utf-8")
        print(f"wrote {mirror}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild new_ZCH_test.json from metadata.csv")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--root-dir", default="ZCH-Data2", help="prefix used in imgpath; use '' for none")
    parser.add_argument("--no-mirror", action="store_true", help="do not also write lesioncls/new_ZCH_test.json")
    args = parser.parse_args()

    data = build(args.metadata, args.split, args.root_dir)
    validate(data, args.metadata, args.split)
    mirror = None if args.no_mirror or args.out != DEFAULT_OUT else MIRROR
    write_json(data, args.out, mirror)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
