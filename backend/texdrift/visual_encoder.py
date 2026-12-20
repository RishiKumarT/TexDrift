"""Frozen CPU visual instrumentation, independent of the deployed detector."""
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .training_data import sha

PREPROCESS = {"geometry": "aspect-preserving bilinear letterbox", "size": 224, "pad_rgb": [114] * 3,
              "color": "RGB", "mean": [.485, .456, .406], "std": [.229, .224, .225],
              "pooling": "global-average", "normalization": "L2"}
DIMENSIONS = 576


@lru_cache(maxsize=1)
def load_encoder():
    import torch
    import torchvision
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    torch.set_num_threads(2)
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    cache = Path(os.getenv("MODEL_ROOT", "data/p2")) / "encoder"
    cache.mkdir(parents=True, exist_ok=True)
    checkpoint = cache / Path(weights.url).name
    if not checkpoint.exists():
        torch.hub.download_url_to_file(weights.url, str(checkpoint), hash_prefix="047dcff4")
    digest = sha(checkpoint)
    if not digest.startswith("047dcff4"):
        raise ValueError("Frozen encoder checkpoint checksum mismatch")
    model = mobilenet_v3_small(weights=None)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False)
    identity = {"architecture": "mobilenet_v3_small", "weights": "IMAGENET1K_V1",
                "weights_sha256": digest, "dimensions": DIMENSIONS, "preprocess": PREPROCESS,
                "torchvision": torchvision.__version__, "source": weights.url}
    return model, identity


def visual_features(image):
    import torch

    started = time.perf_counter()
    model, identity = load_encoder()
    size = PREPROCESS["size"]
    padded = ImageOps.pad(image.convert("RGB"), (size, size), Image.Resampling.BILINEAR, (114,) * 3)
    rgb = np.asarray(padded, dtype=np.float32) / 255
    normalized = (rgb - np.asarray(PREPROCESS["mean"], dtype=np.float32)) / np.asarray(
        PREPROCESS["std"], dtype=np.float32)
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0)
    with torch.inference_mode():
        pooled = model.avgpool(model.features(tensor)).flatten()
        embedding = torch.nn.functional.normalize(pooled, dim=0).tolist()
    if len(embedding) != DIMENSIONS or not np.isfinite(embedding).all():
        raise ValueError("Invalid visual embedding")
    return embedding, identity, (time.perf_counter() - started) * 1000


def scalar_visual(image):
    values = np.asarray(image, dtype=np.float32) / 255
    luminance = values @ np.asarray([.2126, .7152, .0722], dtype=np.float32)
    return {"brightness": float(luminance.mean()), "contrast": float(luminance.std()),
            "mean_rgb": values.mean(axis=(0, 1)).tolist()}


def centroid_distance(embedding, centroid):
    return float(np.clip((1 - np.dot(embedding, centroid)) / 2, 0, 1))


def distributions(values):
    return {"mean": float(np.mean(values)), "std": float(np.std(values)),
            "p05": float(np.quantile(values, .05)), "p95": float(np.quantile(values, .95))}

