"""TransMIL for multiple-instance classification of multi-angle dermoscopy.

Adapted from ``SkinDiagnose/lesioncls/TransMIL.py`` (the model used for the
production SkinDiagnose service) with two changes:

1. the class token is moved to the input's device instead of being forced on
   ``cuda:0``, so the model also runs on CPU and on any GPU index;
2. ``n_classes`` defaults to 2 (MN vs non-MN).

The architecture itself is untouched: a 1024-d feature vector per image, one
Transformer encoder layer with Nyström attention, a pyramid position encoding
module (PPEG), a second encoder layer and a linear head on the class token.
Input is ``(batch, instances, 1024)``, i.e. one bag per lesion.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Resolves to the vendored copy next to this file when the pip package is absent.
from nystrom_attention import NystromAttention

NYSTROM_SOURCE = getattr(NystromAttention, "__module__", "unknown")


class TransLayer(nn.Module):
    def __init__(self, norm_layer=nn.LayerNorm, dim=512):
        super().__init__()
        self.norm = norm_layer(dim)
        self.attn = NystromAttention(
            dim=dim,
            dim_head=dim // 8,
            heads=8,
            num_landmarks=dim // 2,
            pinv_iterations=6,
            residual=True,
            dropout=0.0,
        )

    def forward(self, x):
        return x + self.attn(self.norm(x))


class PPEG(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 7, 1, 7 // 2, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 5 // 2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 3 // 2, groups=dim)

    def forward(self, x, H, W):
        B, _, C = x.shape
        cls_token, feat_token = x[:, 0], x[:, 1:]
        cnn_feat = feat_token.transpose(1, 2).view(B, C, H, W)
        x = self.proj(cnn_feat) + cnn_feat + self.proj1(cnn_feat) + self.proj2(cnn_feat)
        x = x.flatten(2).transpose(1, 2)
        return torch.cat((cls_token.unsqueeze(1), x), dim=1)


class TransMIL(nn.Module):
    def __init__(self, n_classes=2, in_features=1024):
        super().__init__()
        self.pos_layer = PPEG(dim=512)
        self._fc1 = nn.Sequential(nn.Linear(in_features, 512), nn.ReLU())
        self.cls_token = nn.Parameter(torch.randn(1, 1, 512))
        self.n_classes = n_classes
        self.layer1 = TransLayer(dim=512)
        self.layer2 = TransLayer(dim=512)
        self.norm = nn.LayerNorm(512)
        self._fc2 = nn.Linear(512, self.n_classes)

    def forward(self, input):
        h = input.float()  # [B, n, 1024]
        h = self._fc1(h)  # [B, n, 512]

        H = h.shape[1]
        _H = _W = int(np.ceil(np.sqrt(H)))
        add_length = _H * _W - H
        h = torch.cat([h, h[:, :add_length, :]], dim=1)  # [B, N, 512]

        B = h.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1).to(h.device)
        h = torch.cat((cls_tokens, h), dim=1)

        h = self.layer1(h)
        h = self.pos_layer(h, _H, _W)
        h = self.layer2(h)
        h = self.norm(h)[:, 0]

        logits = self._fc2(h)
        return {
            "logits": logits,
            "Y_prob": F.softmax(logits, dim=1),
            "Y_hat": torch.argmax(logits, dim=1),
        }


if __name__ == "__main__":
    model = TransMIL(n_classes=2)
    model.eval()
    out = model(torch.randn(2, 7, 1024))
    print("nystrom implementation:", NYSTROM_SOURCE)
    print({k: tuple(v.shape) for k, v in out.items()})
