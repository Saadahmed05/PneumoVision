"""Final evaluation on the untouched test split.

Example::

    python -m src.evaluate --model-path models/efficientnet_best.keras

Writes ``reports/<name>/metrics.json`` plus confusion-matrix, ROC and
precision-recall figures and a per-image ``predictions.csv``.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import CLASS_NAMES, get_logger, load_config, load_json, resolve_path, save_json

log = get_logger()


def _safe_div(num: float, den: float) -> float | None:
    return float(num / den) if den else None


def compute_metrics(y_true, scores, threshold: float = 0.5) -> dict:
    """Compute classification metrics. Undefined values (e.g. AUC with one class) are ``None``."""
    from sklearn.metrics import (
        average_precision_score,
        classification_report,
        confusion_matrix,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).astype(int).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    if y_true.shape != scores.shape or y_true.size == 0:
        raise ValueError("y_true and scores must be non-empty and the same length")
    y_pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None
    specificity = _safe_div(tn, tn + fp)
    both_classes = len(np.unique(y_true)) == 2

    return {
        "threshold": float(threshold),
        "n_samples": int(y_true.size),
        "class_counts": {CLASS_NAMES[i]: int((y_true == i).sum()) for i in range(2)},
        "accuracy": float((y_pred == y_true).mean()),
        "precision": precision,
        "recall_sensitivity": recall,
        "specificity": specificity,
        "f1": f1,
        "npv": _safe_div(tn, tn + fn),
        "balanced_accuracy": (recall + specificity) / 2 if recall is not None and specificity is not None else None,
        "roc_auc": float(roc_auc_score(y_true, scores)) if both_classes else None,
        "average_precision": float(average_precision_score(y_true, scores)) if both_classes else None,
        "confusion_matrix": {"labels": list(CLASS_NAMES), "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
                             "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=list(CLASS_NAMES), output_dict=True, zero_division=0
        ),
    }


def plot_confusion_matrix(cm: list[list[int]], out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = np.asarray(cm)
    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    annot = np.array([[f"{cm[i, j]}\n({pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])
    fig, ax = plt.subplots(figsize=(5, 4.3))
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=False, xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES, ax=ax, annot_kws={"fontsize": 12})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_roc_pr(y_true, scores, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    if len(np.unique(y_true)) < 2:
        log.warning("ROC / PR curves need both classes; skipped.")
        return []
    paths = []
    fpr, tpr, _ = roc_curve(y_true, scores)
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.plot(fpr, tpr, color="#1d4ed8", lw=2, label=f"AUC = {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color="#94a3b8", lw=1, label="chance")
    ax.set(xlabel="False positive rate (1 - specificity)", ylabel="True positive rate (sensitivity)",
           title="ROC curve (test set)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    paths.append(out_dir / "roc_curve.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_true, scores)
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.plot(recall, precision, color="#0f766e", lw=2, label=f"AP = {auc(recall, precision):.3f}")
    ax.axhline(np.mean(y_true), ls="--", color="#94a3b8", lw=1, label="prevalence")
    ax.set(xlabel="Recall (sensitivity)", ylabel="Precision", title="Precision-recall curve (test set)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    paths.append(out_dir / "pr_curve.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def evaluate(model_path: Path, data_dir: str | None = None, threshold: float | None = None,
             output_name: str | None = None, batch_size: int | None = None) -> dict:
    from src.data_loader import build_tf_dataset, find_dataset_root, index_split, validate_dataset
    from src.model import load_model

    cfg = load_config()
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}\nTrain one first, e.g.: python -m src.train --model efficientnet"
        )
    meta_path = model_path.with_name(model_path.name.replace("_best.keras", "_metadata.json"))
    metadata = load_json(meta_path) if meta_path.exists() else {}
    if threshold is None:
        threshold = float(metadata.get("decision_threshold", cfg["model"]["decision_threshold"]))

    root = find_dataset_root(data_dir or cfg["data"]["data_dir"])
    report = validate_dataset(root, check_integrity=True)
    if not report.is_valid:
        raise RuntimeError("Dataset validation failed:\n" + report.summary())
    test_df = index_split(root, "test", exclude=set(report.corrupt_files))
    log.info("Evaluating %s on %d test images %s", model_path.name, len(test_df),
             test_df["class_name"].value_counts().to_dict())

    model = load_model(model_path)
    size = tuple(metadata.get("image_size", cfg["data"]["image_size"]))
    ds = build_tf_dataset(test_df, size, batch_size or cfg["training"]["batch_size"], training=False)
    scores = model.predict(ds, verbose=1).ravel()
    y_true = test_df["label"].to_numpy()

    metrics = compute_metrics(y_true, scores, threshold)
    name = output_name or metadata.get("model_type") or model_path.stem.replace("_best", "")
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(metrics["confusion_matrix"]["matrix"], out_dir / "confusion_matrix.png")
    plot_roc_pr(y_true, scores, out_dir)
    pd.DataFrame({"path": [Path(p).name for p in test_df["path"]], "true": test_df["class_name"],
                  "pneumonia_score": scores,
                  "pred": np.where(scores >= threshold, CLASS_NAMES[1], CLASS_NAMES[0])}).to_csv(
        out_dir / "predictions.csv", index=False)

    metrics.update({
        "model_checkpoint": model_path.name,
        "model_type": metadata.get("model_type"),
        "smoke_test_model": metadata.get("smoke_test", False),
        "split": "test",
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    save_json(metrics, out_dir / "metrics.json")
    return metrics


def format_metrics(m: dict) -> str:
    def f(v):
        return "n/a" if v is None else f"{v:.4f}"

    cm = m["confusion_matrix"]
    return "\n".join([
        f"Test images: {m['n_samples']}  {m['class_counts']}  threshold={m['threshold']:.3f}",
        f"Accuracy     {f(m['accuracy'])}",
        f"Precision    {f(m['precision'])}",
        f"Recall/Sens. {f(m['recall_sensitivity'])}",
        f"Specificity  {f(m['specificity'])}",
        f"F1-score     {f(m['f1'])}",
        f"ROC-AUC      {f(m['roc_auc'])}",
        f"Confusion matrix [rows=actual NORMAL, PNEUMONIA]: {cm['matrix']}",
        f"False positives (NORMAL flagged as PNEUMONIA): {cm['fp']} | False negatives (missed PNEUMONIA): {cm['fn']}",
    ])


def main(argv=None) -> int:
    cfg = load_config()
    p = argparse.ArgumentParser(description="Evaluate a PneumoVision checkpoint on the test split")
    p.add_argument("--model-path", default=cfg["paths"]["default_model"])
    p.add_argument("--data-dir")
    p.add_argument("--threshold", type=float, help="Decision threshold (default: from model metadata)")
    p.add_argument("--output-name", help="Report folder name under reports/")
    p.add_argument("--batch-size", type=int)
    args = p.parse_args(argv)
    try:
        metrics = evaluate(resolve_path(args.model_path), args.data_dir, args.threshold, args.output_name,
                           args.batch_size)
    except (FileNotFoundError, RuntimeError) as exc:
        log.error("%s", exc)
        return 1
    print(format_metrics(metrics))
    if metrics.get("smoke_test_model"):
        log.warning("This checkpoint came from a smoke-test run; metrics are not representative.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
