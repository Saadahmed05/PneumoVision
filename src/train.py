"""Training entry point for the baseline CNN and EfficientNetB0.

Examples::

    python -m src.train --model efficientnet --epochs 10
    python -m src.train --model efficientnet --epochs 10 --fine-tune --fine-tune-epochs 5
    python -m src.train --model efficientnet --fine-tune-only models/efficientnet_best.keras
    python -m src.train --model baseline --epochs 10
    python -m src.train --model efficientnet --epochs 1 --limit-train 256 --limit-val 64   # smoke test

The test split is never loaded here.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import (
    build_tf_dataset,
    compute_class_weights,
    find_dataset_root,
    make_splits,
    validate_dataset,
)
from src.utils import (
    CLASS_NAMES,
    device_summary,
    get_logger,
    load_config,
    resolve_path,
    save_json,
    set_seed,
)

log = get_logger()


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a PneumoVision model")
    p.add_argument("--model", choices=["efficientnet", "baseline"], default="efficientnet")
    p.add_argument("--config", help="Path to config YAML")
    p.add_argument("--data-dir", help="Path to chest_xray/ (overrides config/env)")
    p.add_argument("--epochs", type=int, help="Phase-1 epochs")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float, help="Phase-1 learning rate")
    p.add_argument("--dropout", type=float)
    p.add_argument("--fine-tune", action="store_true", help="Run phase 2 (unfreeze top backbone layers)")
    p.add_argument("--fine-tune-only", metavar="CHECKPOINT", help="Skip phase 1 and fine-tune this checkpoint")
    p.add_argument("--fine-tune-epochs", type=int)
    p.add_argument("--fine-tune-lr", type=float)
    p.add_argument("--unfreeze-layers", type=int)
    p.add_argument("--tune-threshold", action="store_true",
                   help="Store the validation-optimal (Youden J) threshold instead of the config default")
    p.add_argument("--limit-train", type=int, help="Use a stratified subset of N training images (smoke test)")
    p.add_argument("--limit-val", type=int, help="Use a stratified subset of N validation images (smoke test)")
    p.add_argument("--skip-integrity", action="store_true", help="Skip per-image corruption scan")
    p.add_argument("--output-name", help="Checkpoint base name (default: <model>)")
    return p.parse_args(argv)


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    cfg = copy.deepcopy(cfg)
    t, ft = cfg["training"], cfg["fine_tuning"]
    for key, value in (("epochs", args.epochs), ("batch_size", args.batch_size),
                       ("learning_rate", args.lr), ("dropout", args.dropout)):
        if value is not None:
            t[key] = value
    for key, value in (("epochs", args.fine_tune_epochs), ("learning_rate", args.fine_tune_lr),
                       ("unfreeze_layers", args.unfreeze_layers)):
        if value is not None:
            ft[key] = value
    if args.data_dir:
        cfg["data"]["data_dir"] = args.data_dir
    return cfg


def stratified_subset(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if not n or n >= len(df):
        return df
    frac = n / len(df)
    parts = [g.sample(max(1, int(round(len(g) * frac))), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def make_callbacks(checkpoint_path: Path, monitor: str, tcfg: dict, initial_threshold: float | None = None):
    import keras

    mode = "min" if "loss" in monitor else "max"
    return [
        keras.callbacks.ModelCheckpoint(str(checkpoint_path), monitor=monitor, mode=mode, save_best_only=True,
                                        initial_value_threshold=initial_threshold, verbose=1),
        keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=tcfg["early_stopping_patience"],
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=tcfg["reduce_lr_factor"],
                                          patience=tcfg["reduce_lr_patience"], min_lr=1e-7, verbose=1),
    ]


def plot_history(history: pd.DataFrame, out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = np.arange(1, len(history) + 1)
    for ax, metric, title in ((axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")):
        ax.plot(epochs, history[metric], marker="o", color="#1d4ed8", label="train")
        if f"val_{metric}" in history:
            ax.plot(epochs, history[f"val_{metric}"], marker="o", color="#0f766e", label="validation")
        if "phase" in history and history["phase"].nunique() > 1:
            ft_start = int(np.argmax(history["phase"].to_numpy() == "fine_tune")) + 0.5
            ax.axvline(ft_start, ls="--", color="#64748b", lw=1)
            ax.text(ft_start, ax.get_ylim()[1], " fine-tune", va="top", fontsize=8, color="#64748b")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def youden_threshold(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    from sklearn.metrics import roc_curve

    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, thr = roc_curve(y_true, scores)
    best = int(np.argmax(tpr - fpr))
    return float(np.clip(thr[best], 0.0, 1.0))


def train(args: argparse.Namespace) -> dict:
    import keras

    from src.model import build_model, compile_model, load_model, unfreeze_top_layers

    cfg = apply_overrides(load_config(args.config), args)
    seed = cfg["project"]["seed"]
    set_seed(seed)
    devices = device_summary()
    log.info("TensorFlow %s | device: %s %s", devices["tensorflow"], devices["device"], devices["gpus"] or "")

    # 1-2. Validate dataset and show statistics
    root = find_dataset_root(cfg["data"]["data_dir"])
    report = validate_dataset(root, check_integrity=not args.skip_integrity)
    print(report.summary())
    if not report.is_valid:
        raise SystemExit("Dataset validation failed; fix the issues above and retry.")

    splits = make_splits(root, cfg["data"]["validation_strategy"], cfg["data"]["validation_fraction"], seed,
                         exclude=set(report.corrupt_files))
    train_df = stratified_subset(splits["train"], args.limit_train, seed)
    val_df = stratified_subset(splits["val"], args.limit_val, seed)
    smoke_test = bool(args.limit_train or args.limit_val)
    log.info("Train: %d images %s | Val: %d images %s", len(train_df), train_df["class_name"].value_counts().to_dict(),
             len(val_df), val_df["class_name"].value_counts().to_dict())

    size = tuple(cfg["data"]["image_size"])
    tcfg, ftcfg = cfg["training"], cfg["fine_tuning"]
    train_ds = build_tf_dataset(train_df, size, tcfg["batch_size"], training=True,
                                augmentation_cfg=cfg["augmentation"], seed=seed)
    val_ds = build_tf_dataset(val_df, size, tcfg["batch_size"], training=False)
    class_weight = compute_class_weights(train_df["label"].to_numpy()) if tcfg["use_class_weights"] else None
    if class_weight:
        log.info("Class weights: %s", {CLASS_NAMES[k]: round(v, 3) for k, v in class_weight.items()})

    name = args.output_name or args.model
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    report_dir = resolve_path(cfg["paths"]["reports_dir"]) / name
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt = models_dir / f"{name}_best.keras"
    monitor = tcfg["monitor"]
    histories: list[pd.DataFrame] = []
    pretrained = None
    started = time.time()

    # 3-6. Phase 1: build and train (head only for EfficientNet)
    if args.fine_tune_only:
        model = load_model(resolve_path(args.fine_tune_only))
        prev_meta = resolve_path(args.fine_tune_only).with_name(f"{name}_metadata.json")
        if prev_meta.exists():
            from src.utils import load_json

            pretrained = load_json(prev_meta).get("pretrained_backbone")
        best_phase1 = None
    else:
        model, pretrained = build_model(args.model, cfg)
        compile_model(model, tcfg["learning_rate"])
        model.summary(print_fn=lambda s, **_: log.debug(s))
        log.info("Phase 1: %s | trainable params: %s", model.name,
                 f"{sum(int(np.prod(w.shape)) for w in model.trainable_weights):,}")
        h = model.fit(train_ds, validation_data=val_ds, epochs=tcfg["epochs"], class_weight=class_weight,
                      callbacks=make_callbacks(ckpt, monitor, tcfg), verbose=2)
        histories.append(pd.DataFrame(h.history).assign(phase="initial"))
        best_phase1 = (min if "loss" in monitor else max)(h.history[monitor])

    # Phase 2: optional fine-tuning with a much smaller learning rate
    if args.fine_tune or args.fine_tune_only:
        if args.model != "efficientnet":
            log.warning("Fine-tuning applies to EfficientNet only; skipping for '%s'.", args.model)
        else:
            if ckpt.exists() and not args.fine_tune_only:
                model = load_model(ckpt)  # continue from the best phase-1 weights
            n = unfreeze_top_layers(model, ftcfg["unfreeze_layers"])
            compile_model(model, ftcfg["learning_rate"])
            log.info("Phase 2: fine-tuning %d backbone layers (BatchNorm frozen) at lr=%g", n, ftcfg["learning_rate"])
            h = model.fit(train_ds, validation_data=val_ds, epochs=ftcfg["epochs"], class_weight=class_weight,
                          callbacks=make_callbacks(ckpt, monitor, tcfg, initial_threshold=best_phase1), verbose=2)
            histories.append(pd.DataFrame(h.history).assign(phase="fine_tune"))

    if not ckpt.exists():
        raise SystemExit(f"Training finished but no checkpoint was written to {ckpt}.")

    # Re-score validation with the best checkpoint
    best = load_model(ckpt)
    val_scores = best.predict(val_ds, verbose=0).ravel()
    y_val = val_df["label"].to_numpy()
    from sklearn.metrics import roc_auc_score

    val_auc = float(roc_auc_score(y_val, val_scores)) if len(np.unique(y_val)) > 1 else None
    tuned = youden_threshold(y_val, val_scores)
    threshold = tuned if (args.tune_threshold and tuned is not None) else float(cfg["model"]["decision_threshold"])
    val_acc = float(np.mean((val_scores >= threshold).astype(int) == y_val))

    # 7-10. Persist history, curves, configuration and metadata
    history = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()
    report_dir.mkdir(parents=True, exist_ok=True)
    if not history.empty:
        history.index = np.arange(1, len(history) + 1)
        history.to_csv(report_dir / "history.csv", index_label="epoch")
    metadata = {
        "model_type": args.model,
        "checkpoint": ckpt.name,
        "class_names": list(CLASS_NAMES),
        "image_size": list(size),
        "input_range": [0, 255],
        "decision_threshold": threshold,
        "threshold_source": "validation_youden_j" if threshold == tuned and args.tune_threshold else "config",
        "validation_youden_threshold": tuned,
        "pretrained_backbone": pretrained,
        "gradcam_layer": cfg["model"]["gradcam_layer"] if args.model == "efficientnet" else None,
        "smoke_test": smoke_test,
        "train_images": int(len(train_df)),
        "val_images": int(len(val_df)),
        "validation_strategy": cfg["data"]["validation_strategy"],
        "best_val_auc": val_auc,
        "best_val_accuracy_at_threshold": val_acc,
        "epochs_run": int(len(history)),
        "training_seconds": round(time.time() - started, 1),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tensorflow": devices["tensorflow"],
        "keras": keras.__version__,
        "device": devices["device"],
    }
    save_json(metadata, models_dir / f"{name}_metadata.json")
    save_json({"args": vars(args), "config": cfg, "dataset_counts": report.counts}, report_dir / "training_config.json")
    if not history.empty:  # plotted last, so a plotting problem cannot lose the metadata above
        plot_history(history, report_dir / "training_curves.png")

    log.info("Best checkpoint: %s", ckpt)
    log.info("Validation AUC (best checkpoint): %s | accuracy@%.3f: %.4f",
             f"{val_auc:.4f}" if val_auc is not None else "n/a", threshold, val_acc)
    if smoke_test:
        log.warning("This was a SMOKE TEST on a data subset; metrics are not representative.")
    return metadata


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        train(args)
    except SystemExit as exc:
        if exc.code not in (0, None):
            log.error("%s", exc.code)
            return 1
    except Exception:  # noqa: BLE001
        log.exception("Training failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
