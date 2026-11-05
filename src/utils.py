"""Shared helpers: configuration, paths, seeding, device info and JSON I/O."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

# Fixed, explicit label order. Never derive this from directory listing order.
CLASS_NAMES: tuple[str, str] = ("NORMAL", "PNEUMONIA")
CLASS_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

DISCLAIMER = (
    "PneumoVision is an educational research demonstration. It is NOT a "
    "clinically validated medical device and must not be used for diagnosis "
    "or treatment decisions."
)


def get_logger(name: str = "pneumovision") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load the YAML config and apply environment-variable overrides."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh) or {}

    if os.environ.get("PNEUMOVISION_DATA_DIR"):
        config.setdefault("data", {})["data_dir"] = os.environ["PNEUMOVISION_DATA_DIR"]
    if os.environ.get("PNEUMOVISION_MODEL_PATH"):
        config.setdefault("paths", {})["default_model"] = os.environ["PNEUMOVISION_MODEL_PATH"]

    class_names = tuple(config.get("data", {}).get("class_names", CLASS_NAMES))
    if class_names != CLASS_NAMES:
        raise ValueError(f"class_names must be exactly {list(CLASS_NAMES)} (got {list(class_names)})")
    return config


def resolve_path(path: str | os.PathLike) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and TensorFlow for (best-effort) reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:  # pragma: no cover - TF is a hard dependency elsewhere
        pass


def device_summary() -> dict[str, Any]:
    """Report TensorFlow version and visible GPUs. Training falls back to CPU automatically."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except (RuntimeError, ValueError):
            pass
    return {
        "tensorflow": tf.__version__,
        "gpus": [g.name for g in gpus],
        "device": "GPU" if gpus else "CPU",
    }


def save_json(data: Any, path: str | os.PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=_json_default)
    return path


def load_json(path: str | os.PathLike) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
