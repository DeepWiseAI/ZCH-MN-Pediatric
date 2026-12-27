#!/usr/bin/env python3
"""TransMIL baseline for the ZCH-MN-Pediatric test split.

Same protocol as ``test.py`` (mask-guided lesion crop, 224x224 input, patient-level
aggregation by any-lesion-positive) but the multi-angle images of a lesion are
treated as a bag of instances instead of being averaged:

    images of one lesion -> ResNet-50 backbone (1024-d each) -> TransMIL -> MN / non-MN

The backbone is the same ResNet-50 truncated after ``layer3`` that SkinDiagnose
uses for its feature extractor, so TransMIL operates on 1024-d instance features.
The metric file uses the same nine-column layout as ``test.py``
(``fold`` plus the eight Table 6 quantities), so the folder stays homogeneous and
the body of Table 6 can be filled from it directly.

Examples
--------
    python test_transmil.py --json_path ./ZCH_test.json --fold 0 \\
        --root_path /path/ZCH-Data-test --seg_path /path/ZCH-Data-test-seg

Checkpoint formats understood by ``--ckpt``
-------------------------------------------
1. ``{'backbone': <state dict>, 'transmil': <state dict>}`` - recommended, both
   halves of the model in one file;
2. Lightning ``{'state_dict': {...}}`` with ``model.`` prefixes, as exported by the
   SkinDiagnose training code;
3. a plain ``TransMIL`` state dict.

If the checkpoint does not carry backbone weights, pass ``--backbone_ckpt`` (a
torchvision ResNet-50 state dict) or ``--backbone_pretrained``; otherwise the
backbone stays randomly initialised and the scores are meaningless.
"""

import argparse
import csv
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from Datasets.skin_data_mil import SkinBagDataset
from TransMIL import NYSTROM_SOURCE, TransMIL


BACKBONE_PREFIXES = ("conv1.", "bn1.", "layer1.", "layer2.", "layer3.")
CSV_HEADER = [
    "fold",
    "lesion_acc", "lesion_f1", "lesion_sen", "lesion_spec",
    "pat_acc", "pat_f1", "pat_sen", "pat_spec",
]


def parse_args():
    parser = argparse.ArgumentParser(description="TransMIL test on the ZCH pediatric dermoscopy split")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--bs", type=int, default=8, help="lesions per batch")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--json_path", type=str, default="./ZCH_test.json")
    parser.add_argument("--root_path", default="./ZCH-Data-test")
    parser.add_argument("--seg_path", default="./ZCH-Data-test-seg")
    parser.add_argument("--which_model", type=str, default="transmil")
    parser.add_argument("--ckpt", type=str, default="ckpts_new_splites/transmil_best.pth")
    parser.add_argument("--backbone_ckpt", type=str, default="", help="torchvision resnet50 state dict")
    parser.add_argument("--backbone_pretrained", action="store_true", help="start from torchvision ImageNet weights")
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--max_instances", type=int, default=0, help="cap images per lesion (0 = use all)")
    parser.add_argument("--limit", type=int, default=0, help="only evaluate the first N lesions (debug)")
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


class ResNet50FeatureExtractor(nn.Module):
    """ResNet-50 truncated after layer3: one 1024-d vector per image."""

    def __init__(self, pretrained=False):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet50(weights=weights)
        self.conv1, self.bn1, self.relu = net.conv1, net.bn1, net.relu
        self.maxpool = net.maxpool
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.pool(x).flatten(1)


def split_checkpoint(obj):
    """Return (backbone state dict or None, TransMIL state dict)."""
    if isinstance(obj, dict) and "transmil" in obj:
        return obj.get("backbone"), obj["transmil"]
    if isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        raise TypeError("unexpected checkpoint object type: %s" % type(obj))

    sd = {re.sub(r"^(module\.|model\.)", "", k): v for k, v in obj.items()}
    backbone = {k: v for k, v in sd.items() if k.startswith(BACKBONE_PREFIXES)}
    transmil = {k: v for k, v in sd.items() if k not in backbone}
    return (backbone or None), transmil


def load_backbone(backbone, state_dict):
    if state_dict is None:
        return
    missing, unexpected = backbone.load_state_dict(state_dict, strict=False)
    kept = [k for k in missing if not k.startswith(("layer4.", "fc."))]
    print(f"[backbone] loaded {len(state_dict) - len(unexpected)} tensors; "
          f"missing outside layer4/fc: {len(kept)}; unexpected: {len(unexpected)}")
    if kept:
        print("[backbone] WARNING missing keys, e.g.", kept[:5])


def binary_metrics(labels, preds):
    """Acc, F1, Sen and Spec with MN (label 1) as the positive class: Table 6."""
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    total = tp + tn + fp + fn
    return {
        "acc": (tp + tn) / total if total else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
        "sen": tp / (tp + fn) if (tp + fn) else 0.0,
        "spec": tn / (tn + fp) if (tn + fp) else 0.0,
    }, cm


def format_metrics(metrics):
    return ", ".join(f"{name} {value:.4f}" for name, value in metrics.items())


def save_cm(cm, path, title):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=range(2), yticklabels=range(2), annot_kws={"size": 16})
    plt.xlabel("Predicted", fontsize=16)
    plt.ylabel("Label", fontsize=16)
    plt.title(title, fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if args.device.startswith("cuda") and device.type != "cuda":
        print("[warn] CUDA unavailable, falling back to CPU")

    out_dir = args.out_dir or f"results_new_splits_open_ZCH_test/{args.which_model}"
    os.makedirs(out_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = SkinBagDataset(args.json_path, args.root_path, args.seg_path,
                             transform=transform, max_instances=args.max_instances)
    if args.limit:
        dataset.bags = dataset.bags[: args.limit]
        dataset.labels = dataset.labels[: args.limit]
        dataset.pat_ids = dataset.pat_ids[: args.limit]
    loader = DataLoader(dataset, batch_size=args.bs, shuffle=False, num_workers=args.workers,
                        collate_fn=lambda batch: batch)
    sizes = [len(b) for b in dataset.bags]
    print(f"lesions={len(dataset)} patients={len(set(dataset.pat_ids))} "
          f"images={sum(sizes)} instances/lesion min={min(sizes)} max={max(sizes)} mean={np.mean(sizes):.2f}")
    print("nystrom implementation:", NYSTROM_SOURCE)

    backbone = ResNet50FeatureExtractor(pretrained=args.backbone_pretrained)
    model = TransMIL(n_classes=2)

    if not os.path.isfile(args.ckpt):
        raise SystemExit(
            f"checkpoint not found: {args.ckpt}\n"
            "Train TransMIL first and save {'backbone': ..., 'transmil': ...} there, "
            "or point --ckpt at an existing file."
        )
    ckpt_backbone, ckpt_transmil = split_checkpoint(torch.load(args.ckpt, map_location="cpu", weights_only=False))
    missing, unexpected = model.load_state_dict(ckpt_transmil, strict=False)
    if missing:
        raise SystemExit(f"TransMIL checkpoint is incomplete, missing {len(missing)} tensors e.g. {missing[:5]}")
    if unexpected:
        print("[warn] unexpected TransMIL keys:", unexpected[:5])

    if ckpt_backbone is not None:
        load_backbone(backbone, ckpt_backbone)
    elif args.backbone_ckpt:
        sd = torch.load(args.backbone_ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        load_backbone(backbone, {re.sub(r"^(module\.)", "", k): v for k, v in sd.items()})
    elif not args.backbone_pretrained:
        print("[warn] no backbone weights supplied: instance features are random, scores are meaningless")

    backbone.eval().to(device)
    model.eval().to(device)

    all_labels, all_preds = [], []
    pat_pl = {}
    with torch.no_grad():
        for batch in loader:
            for bag, _, label, pat_id, _paths in batch:
                feats = backbone(bag.to(device))
                logits = model(feats.unsqueeze(0))["logits"]
                pred = int(logits.argmax(dim=1)[0].item())
                all_labels.append(int(label))
                all_preds.append(pred)
                pat_pl.setdefault(pat_id, {"pred": [], "label": []})
                pat_pl[pat_id]["pred"].append(pred)
                pat_pl[pat_id]["label"].append(int(label))

    lesion, cm_lesion = binary_metrics(all_labels, all_preds)
    pat_labels = [1 if any(v["label"]) else 0 for v in pat_pl.values()]
    pat_preds = [1 if any(v["pred"]) else 0 for v in pat_pl.values()]
    patient, cm_pat = binary_metrics(pat_labels, pat_preds)

    print("Lesion-level " + format_metrics(lesion))
    print("Patient-level " + format_metrics(patient))
    print(f"patients evaluated: {len(pat_pl)}")

    save_cm(cm_lesion, os.path.join(out_dir, f"{args.which_model}_lesion_cm.png"),
            "Lesion-level Confusion Matrix")
    save_cm(cm_pat, os.path.join(out_dir, f"{args.which_model}_patient_cm.png"),
            "Patient-level Confusion Matrix")

    values = [round(lesion[name], 4) for name in ("acc", "f1", "sen", "spec")]
    values += [round(patient[name], 4) for name in ("acc", "f1", "sen", "spec")]
    savepath = os.path.join(out_dir, f"{args.which_model}_test_metrics.csv")
    exists = os.path.exists(savepath)
    if exists:
        with open(savepath, newline="") as handle:
            header = next(csv.reader(handle), [])
        if header != CSV_HEADER:
            legacy = savepath.replace('.csv', '.legacy.csv')
            n = 1
            while os.path.exists(legacy):
                n += 1
                legacy = savepath.replace('.csv', f'.legacy{n}.csv')
            os.replace(savepath, legacy)
            print(f"WARNING: {savepath} used the older column layout and was moved to {legacy}")
            exists = False
    with open(savepath, "a", newline="") as handle:
        writer = csv.writer(handle)
        if not exists:
            writer.writerow(CSV_HEADER)
        writer.writerow([args.fold] + values)
    print("saved:", savepath)


if __name__ == "__main__":
    main()
