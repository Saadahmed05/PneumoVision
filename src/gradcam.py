"""Grad-CAM (Selvaraju et al., 2017) for the PneumoVision models.

The heatmap is computed from the gradient of the *class logit* (pre-sigmoid)
with respect to the last convolutional feature map:

* PNEUMONIA (class 1): score = logit
* NORMAL    (class 0): score = -logit

so the map is class-discriminative for the binary sigmoid head.

Limitations: Grad-CAM shows which spatial regions most influenced this model's
score. It is coarse (7x7 for EfficientNetB0 at 224 px), it can highlight
non-anatomical shortcuts (text markers, borders, devices), and a highlighted
region is NOT evidence that pneumonia is present.
"""

from __future__ import annotations

import numpy as np

from src.utils import get_logger

log = get_logger()


class GradCAMError(RuntimeError):
    """Raised when a Grad-CAM heatmap cannot be computed."""


def find_last_conv_layer(model) -> str:
    """Name of the last layer producing a 4D (batch, H, W, C) feature map before pooling."""
    import keras

    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.InputLayer):
            continue
        shape = getattr(layer, "output", None)
        shape = getattr(shape, "shape", None)
        if shape is not None and len(shape) == 4 and shape[1] is not None and shape[1] > 1:
            return layer.name
    raise GradCAMError(f"No 4D convolutional feature map found in model '{model.name}'.")


def resolve_target_layer(model, preferred: str | None = None) -> str:
    names = {layer.name for layer in model.layers}
    if preferred and preferred in names:
        return preferred
    if preferred:
        log.debug("Grad-CAM layer '%s' not in model; detecting automatically.", preferred)
    return find_last_conv_layer(model)


def make_gradcam_heatmap(model, image_batch, layer_name: str | None = None, class_index: int | None = None):
    """Compute a Grad-CAM heatmap in [0, 1] at feature-map resolution.

    Args:
        model: a Keras model built by ``src.model`` (or any model with a 4D conv layer).
        image_batch: array of shape (1, H, W, 3) preprocessed exactly as for prediction.
        layer_name: convolutional layer to explain; detected automatically if missing.
        class_index: 0 (NORMAL) or 1 (PNEUMONIA). Defaults to the predicted class.

    Returns:
        ``(heatmap, info)`` where ``heatmap`` is a float32 (h, w) array and ``info``
        holds the layer used, the explained class and the model score.
    """
    import keras
    import tensorflow as tf

    image_batch = np.asarray(image_batch, dtype=np.float32)
    if image_batch.ndim != 4 or image_batch.shape[0] != 1 or image_batch.shape[-1] != 3:
        raise GradCAMError(f"Expected a single image batch of shape (1, H, W, 3), got {image_batch.shape}")
    if not np.isfinite(image_batch).all():
        raise GradCAMError("Input contains NaN or infinite values.")

    layer_name = resolve_target_layer(model, layer_name)
    names = {layer.name for layer in model.layers}
    has_logits = "logits" in names
    score_tensor = model.get_layer("logits").output if has_logits else model.outputs[0]
    try:
        grad_model = keras.Model(model.inputs, [model.get_layer(layer_name).output, score_tensor, model.outputs[0]])
    except Exception as exc:  # noqa: BLE001
        raise GradCAMError(f"Could not build gradient model for layer '{layer_name}': {exc}") from exc

    inputs = tf.convert_to_tensor(image_batch)
    with tf.GradientTape() as tape:
        conv_out, raw, prob = grad_model(inputs, training=False)
        raw = tf.reshape(raw, [-1])[0]
        if not has_logits:  # convert probability to logit for stable gradients
            p = tf.clip_by_value(raw, 1e-7, 1 - 1e-7)
            raw = tf.math.log(p / (1 - p))
        probability = float(tf.reshape(prob, [-1])[0])
        if class_index is None:
            class_index = int(probability >= 0.5)
        if class_index not in (0, 1):
            raise GradCAMError(f"class_index must be 0 or 1, got {class_index}")
        score = raw if class_index == 1 else -raw

    grads = tape.gradient(score, conv_out)
    if grads is None:
        raise GradCAMError(f"Gradient is None for layer '{layer_name}'; it may be disconnected from the output.")
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))           # (C,)
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)       # (h, w)
    cam = tf.nn.relu(cam).numpy().astype(np.float32)
    if not np.isfinite(cam).all():
        raise GradCAMError("Grad-CAM produced non-finite values.")
    peak = float(cam.max())
    cam = cam / peak if peak > 0 else np.zeros_like(cam)
    info = {
        "layer": layer_name,
        "class_index": class_index,
        "pneumonia_score": probability,
        "empty": peak <= 0,  # no positively contributing region for this class
    }
    return cam, info


def resize_heatmap(heatmap: np.ndarray, width: int, height: int) -> np.ndarray:
    import cv2

    return np.clip(cv2.resize(heatmap.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC), 0, 1)


def overlay_heatmap(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Overlay a [0, 1] heatmap (any size) on an RGB uint8 image at the image's original size."""
    import cv2

    image_rgb = np.asarray(image_rgb)
    if image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
        raise GradCAMError(f"Expected an RGB image (H, W, 3), got {image_rgb.shape}")
    h, w = image_rgb.shape[:2]
    heat = resize_heatmap(heatmap, w, h)
    colored = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(image_rgb.astype(np.uint8), 1 - alpha, colored, alpha, 0)
    return blended.astype(np.uint8)


def side_by_side(image_rgb: np.ndarray, overlay_rgb: np.ndarray) -> np.ndarray:
    """Original and overlay concatenated horizontally (same height)."""
    if image_rgb.shape != overlay_rgb.shape:
        raise GradCAMError("Original and overlay must have the same shape.")
    gap = np.full((image_rgb.shape[0], max(4, image_rgb.shape[1] // 50), 3), 255, np.uint8)
    return np.concatenate([image_rgb, gap, overlay_rgb], axis=1)
