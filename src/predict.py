"""Reusable single-image inference with optional Grad-CAM.

Example::

    python -m src.predict path/to/xray.jpeg --gradcam --out reports/gradcam_example.png

The sigmoid output is a *model score* in [0, 1], not a calibrated clinical
probability. Class scores are reported as NORMAL = 1 - s, PNEUMONIA = s.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.preprocessing import ImageSource, load_image, resize_image
from src.utils import CLASS_NAMES, DISCLAIMER, get_logger, load_config, load_json, resolve_path

log = get_logger()


class ModelNotFoundError(FileNotFoundError):
    """Raised when no trained checkpoint is available. Predictions are never made without one."""


def metadata_path_for(checkpoint: Path) -> Path:
    name = checkpoint.name
    stem = name[: -len("_best.keras")] if name.endswith("_best.keras") else checkpoint.stem
    return checkpoint.with_name(f"{stem}_metadata.json")


@dataclass
class PredictionResult:
    label: str
    class_index: int
    pneumonia_score: float
    threshold: float
    scores: dict[str, float]
    original: np.ndarray = field(repr=False)
    heatmap: np.ndarray | None = field(default=None, repr=False)
    overlay: np.ndarray | None = field(default=None, repr=False)
    gradcam_info: dict[str, Any] | None = None
    gradcam_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "class_index": self.class_index,
            "pneumonia_score": self.pneumonia_score,
            "threshold": self.threshold,
            "scores": self.scores,
            "gradcam": self.gradcam_info,
            "gradcam_error": self.gradcam_error,
        }


class Predictor:
    """Loads a checkpoint once and runs preprocessing identical to training."""

    def __init__(self, model, metadata: dict | None = None, threshold: float | None = None,
                 gradcam_layer: str | None = None):
        cfg = load_config()
        self.model = model
        self.metadata = metadata or {}
        names = self.metadata.get("class_names", list(CLASS_NAMES))
        if list(names) != list(CLASS_NAMES):
            raise ValueError(f"Checkpoint class order {names} does not match expected {list(CLASS_NAMES)}")
        self.image_size = tuple(self.metadata.get("image_size", cfg["data"]["image_size"]))
        self.threshold = float(threshold if threshold is not None
                               else self.metadata.get("decision_threshold", cfg["model"]["decision_threshold"]))
        self.gradcam_layer = gradcam_layer or self.metadata.get("gradcam_layer") or cfg["model"]["gradcam_layer"]
        out_shape = tuple(model.outputs[0].shape)
        if out_shape[-1] != 1:
            raise ValueError(f"Expected a single sigmoid output, model output shape is {out_shape}")

    @classmethod
    def from_checkpoint(cls, path: str | Path | None = None, **kwargs) -> Predictor:
        from src.model import load_model

        path = resolve_path(path or load_config()["paths"]["default_model"])
        if not path.is_file():
            raise ModelNotFoundError(
                f"No trained model checkpoint found at '{path}'. Train one with "
                "'python -m src.train --model efficientnet' or set PNEUMOVISION_MODEL_PATH."
            )
        meta_path = metadata_path_for(path)
        metadata = load_json(meta_path) if meta_path.exists() else {}
        return cls(load_model(path), metadata, **kwargs)

    def preprocess(self, source: ImageSource) -> tuple[np.ndarray, np.ndarray]:
        original = load_image(source)
        batch = resize_image(original, self.image_size).numpy()[None, ...].astype(np.float32)
        return original, batch

    def predict(self, source: ImageSource, gradcam: bool = False, alpha: float = 0.4) -> PredictionResult:
        original, batch = self.preprocess(source)
        score = float(np.asarray(self.model(batch, training=False)).reshape(-1)[0])
        if not np.isfinite(score):
            raise RuntimeError("Model returned a non-finite score.")
        class_index = int(score >= self.threshold)
        result = PredictionResult(
            label=CLASS_NAMES[class_index],
            class_index=class_index,
            pneumonia_score=score,
            threshold=self.threshold,
            scores={CLASS_NAMES[0]: 1.0 - score, CLASS_NAMES[1]: score},
            original=original,
        )
        if gradcam:
            from src.gradcam import GradCAMError, make_gradcam_heatmap, overlay_heatmap

            try:
                heatmap, info = make_gradcam_heatmap(self.model, batch, self.gradcam_layer, class_index)
                result.heatmap = heatmap
                result.overlay = overlay_heatmap(original, heatmap, alpha=alpha)
                result.gradcam_info = info
            except GradCAMError as exc:
                result.gradcam_error = str(exc)
                log.warning("Grad-CAM failed: %s", exc)
        return result


def predict_image(source: ImageSource, model_path: str | Path | None = None, gradcam: bool = False) -> PredictionResult:
    """Convenience wrapper: load the checkpoint and predict a single image."""
    return Predictor.from_checkpoint(model_path).predict(source, gradcam=gradcam)


def main(argv=None) -> int:
    from src.preprocessing import InvalidImageError

    p = argparse.ArgumentParser(description="Classify a chest X-ray (educational demo)")
    p.add_argument("image", help="Path to a PNG/JPEG chest X-ray")
    p.add_argument("--model-path", help="Checkpoint (default: config paths.default_model)")
    p.add_argument("--gradcam", action="store_true", help="Also compute a Grad-CAM overlay")
    p.add_argument("--out", help="Where to save the side-by-side Grad-CAM image")
    args = p.parse_args(argv)
    try:
        result = predict_image(args.image, args.model_path, gradcam=args.gradcam)
    except (ModelNotFoundError, InvalidImageError) as exc:
        log.error("%s", exc)
        return 1
    print(f"Prediction: {result.label}  (PNEUMONIA model score = {result.pneumonia_score:.4f}, "
          f"threshold = {result.threshold:.2f})")
    print(f"Class scores: NORMAL={result.scores['NORMAL']:.4f}  PNEUMONIA={result.scores['PNEUMONIA']:.4f}")
    print("Note: scores are uncalibrated model outputs. " + DISCLAIMER)
    if result.overlay is not None and args.out:
        from PIL import Image

        from src.gradcam import side_by_side

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(side_by_side(result.original, result.overlay)).save(out)
        print(f"Saved Grad-CAM to {out}")
    elif result.gradcam_error:
        print(f"Grad-CAM unavailable: {result.gradcam_error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
