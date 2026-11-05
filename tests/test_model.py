"""Model construction, fine-tuning setup and prediction-module tests (no weight downloads)."""

from __future__ import annotations

import keras
import numpy as np
import pytest

from src.model import (
    EFFICIENTNET_LAST_CONV,
    backbone_layers,
    build_baseline_cnn,
    build_efficientnet,
    compile_model,
    unfreeze_top_layers,
)
from src.predict import ModelNotFoundError, Predictor, metadata_path_for
from src.preprocessing import InvalidImageError
from src.utils import CLASS_NAMES, save_json


@pytest.fixture(scope="module")
def efficientnet():
    model, pretrained = build_efficientnet((224, 224, 3), weights=None)
    assert pretrained is False
    return model


@pytest.fixture(scope="module")
def small_baseline():
    return build_baseline_cnn((64, 64, 3))


def test_baseline_output_shape_and_range(small_baseline):
    out = small_baseline(np.random.default_rng(0).uniform(0, 255, (2, 64, 64, 3)).astype("float32")).numpy()
    assert out.shape == (2, 1)
    assert np.all((out >= 0) & (out <= 1))
    names = [layer.name for layer in small_baseline.layers]
    assert "logits" in names and "prediction" in names and "rescale" in names


def test_efficientnet_structure(efficientnet):
    names = [layer.name for layer in efficientnet.layers]
    assert EFFICIENTNET_LAST_CONV in names  # Grad-CAM target addressable on the outer model
    assert names[-2:] == ["logits", "prediction"]
    assert efficientnet.output_shape == (None, 1)
    out = efficientnet(np.zeros((1, 224, 224, 3), "float32")).numpy()
    assert out.shape == (1, 1) and 0 <= out[0, 0] <= 1


def test_efficientnet_backbone_frozen(efficientnet):
    assert all(not layer.trainable for layer in backbone_layers(efficientnet))
    trainable_names = {w.path.split("/")[0] for w in efficientnet.trainable_weights}
    assert trainable_names <= {"head_dense", "logits"}


def test_unfreeze_keeps_batchnorm_frozen():
    model, _ = build_efficientnet((224, 224, 3), weights=None)
    n = unfreeze_top_layers(model, 30)
    top = backbone_layers(model)[-30:]
    assert n == sum(not isinstance(layer, keras.layers.BatchNormalization) for layer in top)
    for layer in top:
        assert layer.trainable == (not isinstance(layer, keras.layers.BatchNormalization))
    assert all(not layer.trainable for layer in backbone_layers(model)[:-30])
    compile_model(model, 1e-5)  # recompiles cleanly after unfreezing


def test_imagenet_weight_failure_falls_back(monkeypatch):
    """Offline environments must not crash: fall back to random init and report it."""
    import keras.applications as apps

    real = apps.EfficientNetB0

    def fake(*args, weights=None, **kwargs):
        if weights is not None:
            raise OSError("simulated: no network")
        return real(*args, weights=None, **kwargs)

    monkeypatch.setattr(apps, "EfficientNetB0", fake)
    model, pretrained = build_efficientnet((224, 224, 3), weights="imagenet")
    assert pretrained is False and model.output_shape == (None, 1)


def test_baseline_can_take_a_training_step(small_baseline):
    model = compile_model(keras.models.clone_model(small_baseline), 1e-3)
    x = np.random.default_rng(1).uniform(0, 255, (4, 64, 64, 3)).astype("float32")
    hist = model.fit(x, np.array([0, 1, 0, 1], "float32"), epochs=1, verbose=0)
    assert np.isfinite(hist.history["loss"][0])


# ---------------------------------------------------------------- predictor
def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(ModelNotFoundError, match="No trained model"):
        Predictor.from_checkpoint(tmp_path / "does_not_exist.keras")


def test_metadata_path_for(tmp_path):
    assert metadata_path_for(tmp_path / "efficientnet_best.keras").name == "efficientnet_metadata.json"
    assert metadata_path_for(tmp_path / "custom.keras").name == "custom_metadata.json"


@pytest.fixture
def saved_baseline(tmp_path, small_baseline):
    path = tmp_path / "baseline_best.keras"
    small_baseline.save(path)
    save_json({"model_type": "baseline", "class_names": list(CLASS_NAMES), "image_size": [64, 64],
               "decision_threshold": 0.5}, tmp_path / "baseline_metadata.json")
    return path


def test_prediction_output_format(saved_baseline, jpeg_path):
    predictor = Predictor.from_checkpoint(saved_baseline)
    assert predictor.image_size == (64, 64)
    result = predictor.predict(jpeg_path)
    assert result.label in CLASS_NAMES
    assert result.class_index == CLASS_NAMES.index(result.label)
    assert set(result.scores) == set(CLASS_NAMES)
    assert result.scores["NORMAL"] + result.scores["PNEUMONIA"] == pytest.approx(1.0)
    assert result.scores["PNEUMONIA"] == pytest.approx(result.pneumonia_score)
    assert result.class_index == int(result.pneumonia_score >= result.threshold)
    assert result.original.shape[-1] == 3
    d = result.to_dict()
    assert {"label", "scores", "pneumonia_score", "threshold"} <= set(d)


def test_threshold_controls_label(small_baseline, jpeg_path):
    low = Predictor(small_baseline, {"image_size": [64, 64]}, threshold=0.0).predict(jpeg_path)
    high = Predictor(small_baseline, {"image_size": [64, 64]}, threshold=1.0 + 1e-6).predict(jpeg_path)
    assert low.label == "PNEUMONIA" and high.label == "NORMAL"


def test_prediction_matches_direct_model_call(small_baseline, jpeg_path):
    from src.preprocessing import preprocess_for_model

    predictor = Predictor(small_baseline, {"image_size": [64, 64]})
    expected = float(small_baseline(preprocess_for_model(jpeg_path, (64, 64))).numpy()[0, 0])
    assert predictor.predict(jpeg_path).pneumonia_score == pytest.approx(expected, abs=1e-6)


def test_invalid_image_rejected(small_baseline):
    predictor = Predictor(small_baseline, {"image_size": [64, 64]})
    with pytest.raises(InvalidImageError):
        predictor.predict(b"definitely not an image")


def test_wrong_class_order_rejected(small_baseline):
    with pytest.raises(ValueError, match="class order"):
        Predictor(small_baseline, {"class_names": ["PNEUMONIA", "NORMAL"]})
