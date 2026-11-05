"""Image loading, preprocessing, dataset validation, splitting and metric tests."""

from __future__ import annotations

import io

import numpy as np
import pytest

from src.data_loader import (
    assert_no_leakage,
    build_tf_dataset,
    compute_class_weights,
    find_dataset_root,
    index_split,
    make_splits,
    patient_id_from_filename,
    validate_dataset,
)
from src.evaluate import compute_metrics
from src.preprocessing import (
    InvalidImageError,
    decode_and_resize,
    load_image,
    preprocess_for_model,
)
from src.utils import CLASS_NAMES, CLASS_TO_INDEX


# ----------------------------------------------------------------- loading
def test_grayscale_is_replicated_to_three_channels(gray_image):
    arr = load_image(gray_image)
    assert arr.shape == (gray_image.height, gray_image.width, 3)
    assert arr.dtype == np.uint8
    assert np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2])


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "P", "I;16"])
def test_various_modes_become_rgb(gray_image, mode):
    img = gray_image.convert("I").convert(mode) if mode == "I;16" else gray_image.convert(mode)
    assert load_image(img).shape[-1] == 3


def test_load_from_bytes_path_and_array(png_bytes, jpeg_path):
    assert load_image(png_bytes).shape[-1] == 3
    assert load_image(io.BytesIO(png_bytes)).shape[-1] == 3
    assert load_image(jpeg_path).shape[-1] == 3
    float_arr = np.random.default_rng(0).random((32, 32)).astype(np.float32)  # [0,1] floats
    out = load_image(float_arr)
    assert out.dtype == np.uint8 and out.shape == (32, 32, 3) and out.max() > 1


@pytest.mark.parametrize("bad", [b"", b"not an image at all", b"\x89PNG\r\n\x1a\n" + b"\x00" * 50])
def test_invalid_bytes_raise(bad):
    with pytest.raises(InvalidImageError):
        load_image(bad)


def test_truncated_jpeg_raises(jpeg_path):
    data = jpeg_path.read_bytes()
    with pytest.raises(InvalidImageError):
        load_image(data[: len(data) // 3])


def test_unsupported_extension_and_missing_file(tmp_path, gray_image):
    gif = tmp_path / "x.gif"
    gray_image.save(gif, format="GIF")
    with pytest.raises(InvalidImageError, match="Unsupported"):
        load_image(gif)
    with pytest.raises(InvalidImageError, match="not found"):
        load_image(tmp_path / "missing.png")


def test_unsupported_format_bytes(gray_image):
    buf = io.BytesIO()
    gray_image.save(buf, format="BMP")
    with pytest.raises(InvalidImageError, match="Unsupported image format"):
        load_image(buf.getvalue())


def test_tiny_or_malformed_arrays_raise():
    with pytest.raises(InvalidImageError):
        load_image(np.zeros((4, 4), np.uint8))
    with pytest.raises(InvalidImageError):
        load_image(np.zeros((32, 32, 2), np.uint8))


# ----------------------------------------------------------- preprocessing
def test_preprocess_for_model_shape_dtype_range(jpeg_path):
    batch = preprocess_for_model(jpeg_path, (224, 224))
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32
    # [0, 255] contract: EfficientNetB0 normalizes internally, so no /255 here.
    assert batch.min() >= 0 and batch.max() <= 255 and batch.max() > 1.5


def test_training_and_inference_preprocessing_match(jpeg_path):
    """tf.data decode path and single-image path must produce the same tensor."""
    train_side = decode_and_resize(str(jpeg_path), (224, 224)).numpy()
    infer_side = preprocess_for_model(jpeg_path, (224, 224))[0]
    assert train_side.shape == infer_side.shape == (224, 224, 3)
    # JPEG decoders (libjpeg in TF vs Pillow) may differ by a few levels.
    assert np.mean(np.abs(train_side - infer_side)) < 2.0


# ------------------------------------------------------------ class labels
def test_class_mapping_is_fixed():
    assert CLASS_NAMES == ("NORMAL", "PNEUMONIA")
    assert CLASS_TO_INDEX == {"NORMAL": 0, "PNEUMONIA": 1}


def test_index_split_labels(synthetic_dataset):
    df = index_split(synthetic_dataset, "train")
    assert set(df["label"]) == {0, 1}
    for _, row in df.iterrows():
        assert row["label"] == CLASS_TO_INDEX[row["class_name"]]
        assert row["class_name"] in row["path"]


# ------------------------------------------------------- dataset validation
def test_valid_dataset_counts(synthetic_dataset):
    report = validate_dataset(synthetic_dataset)
    assert report.is_valid, report.summary()
    assert report.counts["train"] == {"NORMAL": 12, "PNEUMONIA": 12}
    assert report.counts["test"] == {"NORMAL": 3, "PNEUMONIA": 3}
    assert report.to_frame().loc["train", "TOTAL"] == 24
    assert find_dataset_root(synthetic_dataset) == synthetic_dataset
    assert find_dataset_root(synthetic_dataset.parent) == synthetic_dataset  # nested chest_xray/


def test_missing_folder_is_reported(synthetic_dataset):
    import shutil

    shutil.rmtree(synthetic_dataset / "test" / "NORMAL")
    report = validate_dataset(synthetic_dataset)
    assert not report.is_valid
    assert any("NORMAL" in d for d in report.missing_dirs)


def test_corrupt_and_unsupported_files_are_detected(synthetic_dataset):
    (synthetic_dataset / "train" / "NORMAL" / "IM-9999-0001.jpeg").write_bytes(b"garbage")
    (synthetic_dataset / "train" / "NORMAL" / "notes.txt").write_text("hello")
    (synthetic_dataset / "train" / "NORMAL" / ".DS_Store").write_bytes(b"\x00")
    report = validate_dataset(synthetic_dataset)
    assert report.is_valid  # warnings only
    assert any("IM-9999" in f for f in report.corrupt_files)
    assert any("notes.txt" in f for f in report.unsupported_files)
    assert not any(".DS_Store" in f for f in report.unsupported_files)
    assert report.counts["train"]["NORMAL"] == 12


def test_no_dataset_is_invalid(tmp_path):
    assert not validate_dataset(None).is_valid
    assert not validate_dataset(tmp_path / "nowhere").is_valid


def test_empty_class_folder_is_invalid(synthetic_dataset):
    for f in (synthetic_dataset / "train" / "PNEUMONIA").iterdir():
        f.unlink()
    report = validate_dataset(synthetic_dataset)
    assert not report.is_valid


# ------------------------------------------------------------- splitting
def test_patient_ids():
    assert patient_id_from_filename("person12_bacteria_47.jpeg", "PNEUMONIA") == "PNEUMONIA:person12"
    assert patient_id_from_filename("person12_virus_9.jpeg", "PNEUMONIA") == "PNEUMONIA:person12"
    assert patient_id_from_filename("IM-0115-0001.jpeg", "NORMAL") == "NORMAL:im-0115"
    assert patient_id_from_filename("NORMAL2-IM-1427-0001.jpeg", "NORMAL") == "NORMAL:normal2-im-1427"
    assert patient_id_from_filename("weird.png", "NORMAL") == "NORMAL:weird"


def test_patient_split_has_no_leakage_and_preserves_test(synthetic_dataset):
    splits = make_splits(synthetic_dataset, "patient_split", validation_fraction=0.25, seed=0)
    assert len(splits["val"]) > 0
    assert set(splits["train"]["patient_id"]).isdisjoint(splits["val"]["patient_id"])
    original_test = index_split(synthetic_dataset, "test")
    assert list(splits["test"]["path"]) == list(original_test["path"])
    assert set(splits["train"]["source_split"]) <= {"train", "val"}
    total = len(index_split(synthetic_dataset, "train")) + len(index_split(synthetic_dataset, "val"))
    assert len(splits["train"]) + len(splits["val"]) == total


def test_official_split_and_leakage_check(synthetic_dataset):
    splits = make_splits(synthetic_dataset, "official")
    assert len(splits["val"]) == 4
    bad = dict(splits, val=splits["test"])
    with pytest.raises(RuntimeError, match="leakage"):
        assert_no_leakage(bad)
    with pytest.raises(ValueError):
        make_splits(synthetic_dataset, "random")


def test_class_weights_balance_classes():
    w = compute_class_weights(np.array([0] * 25 + [1] * 75))
    assert w[0] == pytest.approx(2.0) and w[1] == pytest.approx(2 / 3)
    assert compute_class_weights(np.array([1, 1, 1])) == {0: 1.0, 1: 1.0}


def test_tf_dataset_shapes_and_order(synthetic_dataset):
    df = index_split(synthetic_dataset, "test")
    ds = build_tf_dataset(df, (64, 64), batch_size=4, training=False)
    xs, ys = zip(*[(x.numpy(), y.numpy()) for x, y in ds])
    x = np.concatenate(xs)
    assert x.shape == (len(df), 64, 64, 3) and x.dtype == np.float32
    np.testing.assert_array_equal(np.concatenate(ys), df["label"].to_numpy())  # deterministic order
    train_ds = build_tf_dataset(df, (64, 64), batch_size=4, training=True,
                                augmentation_cfg={"enabled": True, "rotation": 0.03, "zoom": 0.1,
                                                  "translation": 0.05, "contrast": 0.1})
    xb, _ = next(iter(train_ds))
    assert xb.shape[1:] == (64, 64, 3)
    assert float(np.min(xb)) >= 0 and float(np.max(xb)) <= 255.0 + 1e-3
    with pytest.raises(ValueError):
        build_tf_dataset(df.iloc[0:0], (64, 64))


# --------------------------------------------------------------- metrics
def test_compute_metrics_known_values():
    y = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    s = [0.1, 0.2, 0.7, 0.3, 0.9, 0.8, 0.4, 0.6, 0.95, 0.85]
    m = compute_metrics(y, s, 0.5)
    cm = m["confusion_matrix"]
    assert (cm["tn"], cm["fp"], cm["fn"], cm["tp"]) == (3, 1, 1, 5)
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["precision"] == pytest.approx(5 / 6)
    assert m["recall_sensitivity"] == pytest.approx(5 / 6)
    assert m["specificity"] == pytest.approx(0.75)
    assert 0 <= m["roc_auc"] <= 1


def test_compute_metrics_handles_undefined():
    m = compute_metrics([1, 1, 1], [0.1, 0.2, 0.3], 0.5)  # single class, no positives predicted
    assert m["roc_auc"] is None and m["precision"] is None and m["specificity"] is None
    assert m["recall_sensitivity"] == 0.0
    with pytest.raises(ValueError):
        compute_metrics([], [], 0.5)
