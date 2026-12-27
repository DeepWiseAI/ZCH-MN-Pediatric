"""Multiple-instance dataset for TransMIL.

``SkinDataset`` in ``skin_data.py`` returns the *mean* image of a lesion, which is
what the CNN/ViT baselines consume. TransMIL instead treats every dermoscopic
image of a lesion as one instance, so this dataset returns the full bag.

The lesion segmentation mask is used to crop the lesion exactly as in
``skin_data.py`` (bounding box of the non-zero mask pixels, whole image when the
mask is empty), so the two pipelines only differ in how the bag is aggregated.
"""

import json

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def crop_lesion(image, mask):
    """Crop an image to the bounding box of its segmentation mask."""
    mask_np = np.array(mask)
    nonzero = np.nonzero(mask_np)
    if len(nonzero[0]) > 0:
        top, bottom = min(nonzero[0]), max(nonzero[0])
        left, right = min(nonzero[1]), max(nonzero[1])
    else:
        top, left = 0, 0
        bottom, right = image.size[1], image.size[0]
    return image.crop((left, top, right, bottom))


class SkinBagDataset(Dataset):
    """One item per lesion: (bag of images, label, patient id, image paths)."""

    def __init__(self, json_file, root_path, seg_path, transform=None, max_instances=0):
        with open(json_file) as handle:
            data = json.load(handle)

        self.transform = transform
        self.max_instances = max_instances
        self.root_path = root_path
        self.seg_path = seg_path
        self.pat_ids = []
        self.bags = []
        self.labels = []

        for pat_id, nodes in data.items():
            for node in nodes:
                paths = [f"{root_path}/{rel}" if not rel.startswith(root_path) else rel for rel in node["imgpath"]]
                if max_instances and len(paths) > max_instances:
                    paths = paths[:max_instances]
                self.pat_ids.append(pat_id)
                self.bags.append(paths)
                self.labels.append(node["label"])

    def __len__(self):
        return len(self.bags)

    def __getitem__(self, idx):
        paths = self.bags[idx]
        images = []
        for path in paths:
            image = Image.open(path).convert("RGB")
            mask_path = path.replace(self.root_path, self.seg_path).replace(".jpeg", ".png")
            mask = Image.open(mask_path).convert("L")
            image = crop_lesion(image, mask)
            images.append(self.transform(image) if self.transform else image)
        bag = torch.stack(images)
        return bag, "", self.labels[idx], self.pat_ids[idx], paths
