"""Common model, preprocessing, and inference."""

from PIL import Image, ImageOps
import torch
import timm
from torchvision.transforms import v2

ARCH = "vit_small_patch16_224.augreg_in21k_ft_in1k"


def build(pretrained=True):
    return timm.create_model(ARCH, pretrained=pretrained, num_classes=2)


def preprocessing(model):
    cfg = timm.data.resolve_model_data_config(model)
    return v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=cfg["mean"], std=cfg["std"]),
        ]
    )


def letterbox(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.pad(
        image, (224, 224), method=Image.Resampling.BICUBIC, color=(0, 0, 0)
    )


