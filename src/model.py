"""Model definitions: a small baseline CNN and an EfficientNetB0 transfer-learning model.

Both models take float32 images in [0, 255] (see ``src/preprocessing.py``) and
end with a linear ``logits`` layer followed by a sigmoid ``prediction`` layer.
Keeping the logit as a named layer lets Grad-CAM differentiate the
pre-sigmoid score, which avoids vanishing gradients for confident predictions.

The EfficientNetB0 backbone is built *inline* (``input_tensor=``) rather than
nested as a single sub-model layer, so every convolutional layer, including
``top_activation`` used by Grad-CAM, is directly addressable on the final model.
"""

from __future__ import annotations

import keras
from keras import layers

from src.utils import get_logger

log = get_logger()

BASELINE_NAME = "pneumovision_baseline"
EFFICIENTNET_NAME = "pneumovision_efficientnet"
HEAD_PREFIX = "head_"
EFFICIENTNET_LAST_CONV = "top_activation"


def _classification_head(x, dropout: float, dense_units: int):
    x = layers.GlobalAveragePooling2D(name=f"{HEAD_PREFIX}gap")(x)
    x = layers.Dropout(dropout, name=f"{HEAD_PREFIX}dropout_1")(x)
    if dense_units:
        x = layers.Dense(dense_units, activation="relu", name=f"{HEAD_PREFIX}dense")(x)
        x = layers.Dropout(dropout, name=f"{HEAD_PREFIX}dropout_2")(x)
    logits = layers.Dense(1, name="logits")(x)
    return layers.Activation("sigmoid", dtype="float32", name="prediction")(logits)


def build_baseline_cnn(input_shape=(224, 224, 3), dropout: float = 0.3, dense_units: int = 64) -> keras.Model:
    """A compact CNN trained from scratch, used as a comparison point."""
    inputs = keras.Input(shape=input_shape, name="image")
    x = layers.Rescaling(1.0 / 255, name="rescale")(inputs)
    for i, filters in enumerate((32, 64, 128, 128), start=1):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu", name=f"conv{i}a")(x)
        x = layers.Conv2D(filters, 3, padding="same", activation="relu", name=f"conv{i}b")(x)
        if i < 4:
            x = layers.MaxPooling2D(name=f"pool{i}")(x)
            x = layers.Dropout(dropout / 2, name=f"drop{i}")(x)
    outputs = _classification_head(x, dropout, dense_units)
    return keras.Model(inputs, outputs, name=BASELINE_NAME)


def build_efficientnet(
    input_shape=(224, 224, 3),
    dropout: float = 0.3,
    dense_units: int = 128,
    weights: str | None = "imagenet",
) -> tuple[keras.Model, bool]:
    """EfficientNetB0 (ImageNet) with a frozen backbone and a small trainable head.

    Returns ``(model, pretrained)``. If the ImageNet weights cannot be
    downloaded (e.g. offline), a warning is logged and random initialization is
    used; ``pretrained`` reports which one happened so it can be recorded.
    """
    from keras.applications import EfficientNetB0

    inputs = keras.Input(shape=input_shape, name="image")
    pretrained = weights is not None
    try:
        backbone = EfficientNetB0(include_top=False, weights=weights, input_tensor=inputs)
    except Exception as exc:  # noqa: BLE001 - network / cache errors
        if weights is None:
            raise
        log.warning("Could not load EfficientNetB0 '%s' weights (%s). Falling back to random init.", weights, exc)
        inputs = keras.Input(shape=input_shape, name="image")
        backbone = EfficientNetB0(include_top=False, weights=None, input_tensor=inputs)
        pretrained = False

    backbone.trainable = False  # phase 1: train only the head
    outputs = _classification_head(backbone.output, dropout, dense_units)
    return keras.Model(inputs, outputs, name=EFFICIENTNET_NAME), pretrained


def backbone_layers(model: keras.Model) -> list[keras.layers.Layer]:
    """Layers of the inline EfficientNet backbone (everything up to ``top_activation``)."""
    names = [layer.name for layer in model.layers]
    if EFFICIENTNET_LAST_CONV not in names:
        raise ValueError(f"Model '{model.name}' has no '{EFFICIENTNET_LAST_CONV}' layer; not an EfficientNet model.")
    end = names.index(EFFICIENTNET_LAST_CONV)
    return [layer for layer in model.layers[: end + 1] if not isinstance(layer, keras.layers.InputLayer)]


def unfreeze_top_layers(model: keras.Model, n_layers: int) -> int:
    """Unfreeze the top ``n_layers`` backbone layers for fine-tuning.

    BatchNormalization layers stay frozen: with small batches their running
    statistics would otherwise drift and destroy the pretrained features.
    Returns the number of layers actually made trainable.
    """
    layers_ = backbone_layers(model)
    for layer in layers_:
        layer.trainable = False
    unfrozen = 0
    for layer in layers_[-n_layers:] if n_layers > 0 else []:
        if isinstance(layer, layers.BatchNormalization):
            continue
        layer.trainable = True
        unfrozen += 1
    return unfrozen


def default_metrics() -> list:
    return [
        keras.metrics.BinaryAccuracy(name="accuracy"),
        keras.metrics.AUC(name="auc"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
    ]


def compile_model(model: keras.Model, learning_rate: float) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=default_metrics(),
    )
    return model


def build_model(model_type: str, cfg: dict) -> tuple[keras.Model, bool]:
    """Build (uncompiled) model by type name from the config. Returns ``(model, pretrained)``."""
    size = tuple(cfg["data"]["image_size"])
    tcfg = cfg["training"]
    if model_type == "baseline":
        return build_baseline_cnn((*size, 3), dropout=tcfg["dropout"]), False
    if model_type == "efficientnet":
        return build_efficientnet(
            (*size, 3), dropout=tcfg["dropout"], dense_units=tcfg["dense_units"],
            weights=cfg["model"].get("efficientnet_weights"),
        )
    raise ValueError(f"Unknown model type '{model_type}' (use 'baseline' or 'efficientnet')")


def load_model(path) -> keras.Model:
    """Load a saved ``.keras`` checkpoint (inference only; not recompiled)."""
    return keras.models.load_model(path, compile=False)
