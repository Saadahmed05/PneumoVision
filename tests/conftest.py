"""Shared synthetic fixtures. No test touches the network, Kaggle or ImageNet weights."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # deterministic CPU-only tests

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _xray_like(seed: int, size=(96, 80), mode="L") -> Image.Image:
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w]
    base = 120 + 60 * np.exp(-(((xx - w / 2) / (w / 3)) ** 2 + ((yy - h / 2) / (h / 2.5)) ** 2))
    arr = np.clip(base + rng.normal(0, 15, size), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    return img.convert(mode) if mode != "L" else img


@pytest.fixture
def gray_image() -> Image.Image:
    return _xray_like(0)


@pytest.fixture
def png_bytes(gray_image) -> bytes:
    buf = io.BytesIO()
    gray_image.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def jpeg_path(tmp_path, gray_image) -> Path:
    path = tmp_path / "sample.jpeg"
    gray_image.save(path, format="JPEG")
    return path


def make_synthetic_dataset(root: Path, per_class: dict | None = None) -> Path:
    """Create chest_xray/{train,val,test}/{NORMAL,PNEUMONIA} with realistic file names."""
    per_class = per_class or {"train": 12, "val": 2, "test": 3}
    seed = 0
    split_prefix = {"train": 1, "val": 2, "test": 3}
    for split, n in per_class.items():
        for cls in ("NORMAL", "PNEUMONIA"):
            folder = root / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                seed += 1
                patient = f"{split_prefix[split]}{i // 2:03d}"  # two images per patient
                name = f"IM-{patient}-{i:04d}.jpeg" if cls == "NORMAL" else f"person{patient}_bacteria_{i}.jpeg"
                _xray_like(seed, mode="L" if i % 2 else "RGB").save(folder / name, format="JPEG")
    return root


@pytest.fixture
def synthetic_dataset(tmp_path) -> Path:
    return make_synthetic_dataset(tmp_path / "chest_xray")
