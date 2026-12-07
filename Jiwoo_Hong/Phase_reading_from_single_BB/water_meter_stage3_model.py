"""Stage III: shared ResNet-18 + 1-layer Transformer for register digit recognition.

Expects the batch returned by water_meter_stage3_dataset.py:
  images: (B, N, 3, 64, 32), mask: (B, N) True at real digit positions.
Outputs (B, N, 10) *logits* (no softmax; use cross entropy).

Quick local test (does not download pretrained weights):
  python water_meter_stage3_model.py --smoke-test /path/to/dataset

Actual training initialization:
  model = WaterMeterRecognizer(pretrained=True)
  # pretrained=True downloads official torchvision ResNet-18 weights if absent.
"""
from __future__ import annotations

import argparse
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from water_meter_stage3_dataset import IGNORE_INDEX

PRETRAINED_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


class WaterMeterRecognizer(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        max_digits: int = 6,
        d_model: int = 512,
        nhead: int = 4,
        ff_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model != 512:
            raise ValueError("ResNet-18 with its final FC removed yields 512-dimensional vectors")
        if max_digits < 6:
            raise ValueError("The shared dataset contains up to six digit slots")
        backbone = resnet18(weights=PRETRAINED_WEIGHTS if pretrained else None)
        backbone.fc = nn.Identity()  # Retain ResNet's global average pooling
        self.backbone = backbone
        self.position_embedding = nn.Embedding(max_digits, d_model)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=ff_dim,
                dropout=dropout,
                activation="relu",
                batch_first=True,
            ),
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.classifier = nn.Linear(d_model, 10)
        self.max_digits = max_digits

    def forward(self, images: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if images.ndim != 5:
            raise ValueError("Expected images with shape (B, N, 3, H, W)")
        b, n, c, h, w = images.shape
        if c != 3 or not 1 <= n <= self.max_digits:
            raise ValueError(f"Expected RGB images and N <= {self.max_digits}; got {tuple(images.shape)}")
        flat_images = images.reshape(b * n, c, h, w)
        padding_mask = None
        if mask is None:
            features = self.backbone(flat_images).reshape(b, n, 512)
        else:
            if mask.shape != (b, n) or mask.dtype != torch.bool:
                raise ValueError("mask must be boolean with shape (B, N)")
            if not mask.any(dim=1).all():
                raise ValueError("Each register requires at least one real digit")
            # Filter padding before ResNet to protect training BatchNorm statistics.
            flat_mask = mask.reshape(b * n)
            valid_features = self.backbone(flat_images[flat_mask])
            flat_features = valid_features.new_zeros((b * n, 512))
            flat_features[flat_mask] = valid_features
            features = flat_features.reshape(b, n, 512)
            padding_mask = ~mask

        positions = torch.arange(n, device=images.device)
        tokens = features + self.position_embedding(positions).unsqueeze(0)
        encoded = self.encoder(tokens, src_key_padding_mask=padding_mask)
        return self.classifier(encoded)


def recognition_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Digit-level cross-entropy, ignoring padding labels (-100)."""
    if logits.shape[:-1] != labels.shape or logits.shape[-1] != 10:
        raise ValueError("Expected logits (B,N,10) and labels (B,N)")
    return F.cross_entropy(logits.reshape(-1, 10), labels.reshape(-1), ignore_index=IGNORE_INDEX)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", metavar="DATASET_DIR", required=True)
    args = parser.parse_args()
    from water_meter_stage3_dataset import make_loaders

    torch.manual_seed(42)
    # Smoke test without internet / downloads; real training should use pretrained=True.
    model = WaterMeterRecognizer(pretrained=False)
    model.eval()
    loader = make_loaders(args.smoke_test, batch_size=2, num_workers=0)["train"]
    batch = next(iter(loader))
    with torch.no_grad():
        logits = model(batch["images"], batch["mask"])
        loss = recognition_loss(logits, batch["labels"])
    print("Images:", tuple(batch["images"].shape))
    print("Logits:", tuple(logits.shape))
    print("Mask:", batch["mask"].tolist())
    print("Loss (untrained model):", round(loss.item(), 4))
    assert logits.shape == (*batch["labels"].shape, 10)
    assert torch.isfinite(loss)
    print("Stage III model smoke test PASSED")


if __name__ == "__main__":
    main()
