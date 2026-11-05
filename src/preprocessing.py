"""Image loading and preprocessing shared by training and inference.

Normalization contract
----------------------
Every model in this project receives float32 pixels in the range [0, 255]
with shape (224, 224, 3).

* Keras 3 ``EfficientNetB0`` contains its own ``Rescaling`` + ``Normalization``
  layers, and ``keras.applications.efficientnet.preprocess_input`` is a
  pass-through. Dividing by 255 beforehand would normalize twice and silently
  degrade the pretrained features.
* The baseline CNN has a ``Rescaling(1/255)`` layer as its first layer.

Because normalization lives inside the models, the same function
(:func:`resize_image`) is used by the ``tf.data`` training pipeline and by the
single-image inference path, so train/serve preprocessing cannot drift apart.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = (".jpeg", ".jpg", ".png")
DEFAULT_IMAGE_SIZE = (224, 224)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

ImageSource = Union[str, os.PathLike, bytes, io.IOBase, Image.Image, np.ndarray]


class InvalidImageError(ValueError):
    """Raised when an input cannot be interpreted as a supported image."""


def _pil_to_rgb_array(img: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(img)
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        # 16-bit / float grayscale: rescale to 8-bit instead of clipping.
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
        img = Image.fromarray(arr.astype(np.uint8), mode="L")
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (0, 0, 0, 255))
        img = Image.alpha_composite(background, img)
    # "L" (grayscale) -> RGB replicates the single channel three times.
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _array_to_rgb(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3 or arr.shape[-1] not in (1, 3, 4):
        raise InvalidImageError(f"Expected an HxW, HxWx1, HxWx3 or HxWx4 array, got shape {arr.shape}")
    if arr.shape[0] < 8 or arr.shape[1] < 8:
        raise InvalidImageError(f"Image is too small ({arr.shape[1]}x{arr.shape[0]} px)")
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr)


def load_image(source: ImageSource) -> np.ndarray:
    """Load an image from a path, bytes, file-like object, PIL image or array.

    Returns a ``uint8`` RGB array of shape (H, W, 3). Grayscale inputs are
    replicated to three channels. Raises :class:`InvalidImageError` for
    unsupported, unreadable or corrupt inputs.
    """
    if isinstance(source, np.ndarray):
        return _array_to_rgb(source)
    if isinstance(source, Image.Image):
        return _array_to_rgb(_pil_to_rgb_array(source))

    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if not path.exists():
            raise InvalidImageError(f"File not found: {path}")
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise InvalidImageError(
                f"Unsupported file type '{path.suffix}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )
        data = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    elif hasattr(source, "read"):
        data = source.read()
    else:
        raise InvalidImageError(f"Unsupported image source type: {type(source).__name__}")

    if not data:
        raise InvalidImageError("The image file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise InvalidImageError(f"Image exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB size limit.")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()  # detects truncated / corrupt files
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in ("JPEG", "PNG", "MPO"):
                raise InvalidImageError(f"Unsupported image format '{img.format}'. Use PNG or JPEG.")
            img.load()
            arr = _pil_to_rgb_array(img)
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError(f"Could not read image (corrupt or not an image): {exc}") from exc
    return _array_to_rgb(arr)


def resize_image(image: Any, image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE):
    """Resize an RGB image tensor/array to ``image_size`` and cast to float32 in [0, 255].

    This is the single resize implementation used by both training and inference.
    """
    import tensorflow as tf

    image = tf.convert_to_tensor(image)
    image = tf.image.resize(image, image_size, method="bilinear", antialias=True)
    return tf.clip_by_value(tf.cast(image, tf.float32), 0.0, 255.0)


def preprocess_for_model(source: ImageSource, image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    """Load + resize a single image into a model-ready batch of shape (1, H, W, 3)."""
    rgb = load_image(source)
    resized = resize_image(rgb, tuple(image_size)).numpy()
    return resized[None, ...].astype(np.float32)


def decode_and_resize(path, image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE):
    """TensorFlow graph function: read an image file and return a (H, W, 3) float32 tensor."""
    import tensorflow as tf

    raw = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, dtype=tf.uint8, expand_animations=False)
    image.set_shape([None, None, 3])
    return resize_image(image, image_size)


def build_augmentation(aug_cfg: dict | None = None):
    """Conservative augmentation pipeline (training only). Returns ``None`` if disabled."""
    import keras
    from keras import layers

    aug_cfg = aug_cfg or {}
    if not aug_cfg.get("enabled", True):
        return None
    return keras.Sequential(
        [
            layers.RandomRotation(aug_cfg.get("rotation", 0.03), fill_mode="constant"),
            layers.RandomZoom(aug_cfg.get("zoom", 0.10), fill_mode="constant"),
            layers.RandomTranslation(
                aug_cfg.get("translation", 0.05), aug_cfg.get("translation", 0.05), fill_mode="constant"
            ),
            layers.RandomContrast(aug_cfg.get("contrast", 0.10)),
        ],
        name="augmentation",
    )
