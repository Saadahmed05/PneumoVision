"""Grad-CAM tests against the real EfficientNetB0 architecture (random weights, no download)."""

from __future__ import annotations

import numpy as np
import pytest

from src.gradcam import (
    GradCAMError,
    find_last_conv_layer,
    make_gradcam_heatmap,
    overlay_heatmap,
    side_by_side,
)
from src.model import EFFICIENTNET_LAST_CONV, build_baseline_cnn, build_efficientnet
from src.predict import Predictor
from src.preprocessing import preprocess_for_model


@pytest.fixture(scope="module")
def effnet():
    model, _ = build_efficientnet((224, 224, 3), weights=None)
    return model


@pytest.fixture
def batch(jpeg_path):
    return preprocess_for_model(jpeg_path, (224, 224))


def test_last_conv_layer_detected_on_efficientnet(effnet):
    assert find_last_conv_layer(effnet) == EFFICIENTNET_LAST_CONV


def test_heatmap_shape_and_range(effnet, batch):
    heatmap, info = make_gradcam_heatmap(effnet, batch, EFFICIENTNET_LAST_CONV)
    assert heatmap.shape == (7, 7)  # EfficientNetB0 top feature map at 224 px
    assert heatmap.dtype == np.float32
    assert np.isfinite(heatmap).all() and heatmap.min() >= 0 and heatmap.max() <= 1
    assert info["layer"] == EFFICIENTNET_LAST_CONV and info["class_index"] in (0, 1)
    assert 0 <= info["pneumonia_score"] <= 1


def test_both_classes_are_explainable_and_differ(effnet, batch):
    h0, i0 = make_gradcam_heatmap(effnet, batch, class_index=0)
    h1, i1 = make_gradcam_heatmap(effnet, batch, class_index=1)
    assert i0["class_index"] == 0 and i1["class_index"] == 1
    # With score = +/-logit, at least one class must have a non-empty map, and they cannot be identical.
    assert (h0.max() > 0) or (h1.max() > 0)
    assert not np.allclose(h0, h1)


def test_auto_layer_when_configured_name_missing(effnet, batch):
    heatmap, info = make_gradcam_heatmap(effnet, batch, layer_name="no_such_layer")
    assert info["layer"] == EFFICIENTNET_LAST_CONV and heatmap.shape == (7, 7)


def test_overlay_matches_original_size(gray_image):
    original = np.asarray(gray_image.convert("RGB"))
    heat = np.random.default_rng(0).random((7, 7)).astype(np.float32)
    overlay = overlay_heatmap(original, heat, alpha=0.4)
    assert overlay.shape == original.shape and overlay.dtype == np.uint8
    combo = side_by_side(original, overlay)
    assert combo.shape[0] == original.shape[0] and combo.shape[1] > 2 * original.shape[1]


@pytest.mark.parametrize("bad", [np.zeros((224, 224, 3)), np.zeros((2, 224, 224, 3)), np.zeros((1, 224, 224, 1))])
def test_invalid_input_shapes_raise(effnet, bad):
    with pytest.raises(GradCAMError):
        make_gradcam_heatmap(effnet, bad.astype("float32"))


def test_nan_input_and_bad_class_raise(effnet, batch):
    nan_batch = batch.copy()
    nan_batch[0, 0, 0, 0] = np.nan
    with pytest.raises(GradCAMError):
        make_gradcam_heatmap(effnet, nan_batch)
    with pytest.raises(GradCAMError):
        make_gradcam_heatmap(effnet, batch, class_index=2)


def test_overlay_rejects_non_rgb():
    with pytest.raises(GradCAMError):
        overlay_heatmap(np.zeros((10, 10), np.uint8), np.zeros((7, 7)))


def test_gradcam_on_baseline_cnn(jpeg_path):
    model = build_baseline_cnn((64, 64, 3))
    heatmap, info = make_gradcam_heatmap(model, preprocess_for_model(jpeg_path, (64, 64)))
    assert info["layer"] == "conv4b" and heatmap.shape == (8, 8)


def test_predictor_gradcam_end_to_end(effnet, jpeg_path, gray_image):
    predictor = Predictor(effnet, {"image_size": [224, 224], "gradcam_layer": EFFICIENTNET_LAST_CONV})
    result = predictor.predict(jpeg_path, gradcam=True)
    assert result.gradcam_error is None
    assert result.overlay.shape == (gray_image.height, gray_image.width, 3)  # original resolution
    assert result.heatmap.shape == (7, 7)
    assert result.gradcam_info["class_index"] == result.class_index
