"""Dataset discovery, validation, splitting and tf.data pipelines.

Dataset: "Chest X-Ray Images (Pneumonia)" (Kermany et al., 2018), mirrored on
Kaggle at https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Expected layout::

    chest_xray/
      train/{NORMAL,PNEUMONIA}/
      val/{NORMAL,PNEUMONIA}/
      test/{NORMAL,PNEUMONIA}/

CLI::

    python -m src.data_loader --validate            # validate + print statistics
    python -m src.data_loader --validate --explore  # also save EDA figures to reports/
    python -m src.data_loader --download            # optional download via kagglehub
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.preprocessing import ALLOWED_EXTENSIONS, build_augmentation, decode_and_resize
from src.utils import CLASS_NAMES, CLASS_TO_INDEX, PROJECT_ROOT, get_logger, load_config, resolve_path

SPLITS = ("train", "val", "test")
KAGGLE_DATASET = "paultimothymooney/chest-xray-pneumonia"
IGNORED_FILES = {".ds_store", "thumbs.db", "desktop.ini"}

log = get_logger()

DATASET_HELP = f"""
How to obtain the dataset
-------------------------
1. Manual (recommended): sign in to Kaggle, open
   https://www.kaggle.com/datasets/{KAGGLE_DATASET}
   download the archive and extract it so that this folder exists:
       <somewhere>/chest_xray/train/NORMAL ...
   Then either move it to  PneumoVision/data/chest_xray  or set
       PNEUMOVISION_DATA_DIR=<somewhere>/chest_xray
   Tip: if the project lives in a cloud-synced folder (OneDrive/Dropbox),
   keep the dataset (about 2.3 GB download) outside it and use PNEUMOVISION_DATA_DIR.
2. Automatic: run  python -m src.data_loader --download
   (uses kagglehub; configure Kaggle credentials via ~/.kaggle/kaggle.json
   or KAGGLE_USERNAME / KAGGLE_KEY if anonymous download is refused).
Check the dataset page for its license and usage terms before use.
"""


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def is_dataset_root(path: Path) -> bool:
    return all((path / split / cls).is_dir() for split in SPLITS for cls in CLASS_NAMES)


def _candidate_roots(configured: Path) -> Iterable[Path]:
    yield configured
    yield configured / "chest_xray"
    yield PROJECT_ROOT / "data" / "chest_xray"
    yield PROJECT_ROOT / "data" / "chest_xray" / "chest_xray"
    cache = Path.home() / ".cache" / "kagglehub" / "datasets" / KAGGLE_DATASET
    if cache.exists():
        for version in sorted(cache.glob("versions/*"), reverse=True):
            yield version / "chest_xray"
            yield version / "chest_xray" / "chest_xray"
            yield version


def find_dataset_root(data_dir: str | Path | None = None) -> Path | None:
    """Return the first directory that matches the expected layout, or ``None``."""
    if data_dir is None:
        data_dir = load_config()["data"]["data_dir"]
    for candidate in _candidate_roots(resolve_path(data_dir)):
        if "__MACOSX" in candidate.parts:
            continue
        if candidate.is_dir() and is_dataset_root(candidate):
            return candidate
    return None


def download_dataset(retries: int = 5) -> Path:
    """Download the dataset via kagglehub (never uses hardcoded credentials).

    Interrupted downloads are retried; kagglehub resumes a partial archive where it can.
    """
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("kagglehub is not installed. Run: pip install kagglehub") from exc
    log.info("Downloading %s via kagglehub (~2.3 GB archive). This can take a while...", KAGGLE_DATASET)
    path, last_error = None, None
    for attempt in range(1, retries + 1):
        try:
            path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
            break
        except Exception as exc:  # noqa: BLE001 - surface any network/auth error with guidance
            last_error = exc
            log.warning("Download attempt %d/%d failed: %s", attempt, retries, exc)
    if path is None:
        raise RuntimeError(f"Kaggle download failed: {last_error}\n{DATASET_HELP}") from last_error
    root = find_dataset_root(path)
    if root is None:
        raise RuntimeError(f"Downloaded to {path}, but no valid chest_xray layout was found inside.")
    log.info("Dataset available at %s", root)
    return root


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@dataclass
class DatasetReport:
    root: Path | None
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    missing_dirs: list[str] = field(default_factory=list)
    corrupt_files: list[str] = field(default_factory=list)
    unsupported_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def to_frame(self) -> pd.DataFrame:
        frame = pd.DataFrame(self.counts).T.reindex(index=list(SPLITS), columns=list(CLASS_NAMES)).fillna(0)
        frame = frame.astype(int)
        frame["TOTAL"] = frame.sum(axis=1)
        return frame

    def summary(self) -> str:
        lines = [f"Dataset root: {self.root}"]
        if self.counts:
            lines.append(self.to_frame().to_string())
        for title, items in (
            ("Missing directories", self.missing_dirs),
            ("Corrupt files", self.corrupt_files),
            ("Unsupported files", self.unsupported_files),
        ):
            if items:
                shown = "\n  ".join(items[:10])
                more = f"\n  ... and {len(items) - 10} more" if len(items) > 10 else ""
                lines.append(f"{title} ({len(items)}):\n  {shown}{more}")
        lines += [f"WARNING: {w}" for w in self.warnings]
        lines += [f"ERROR: {e}" for e in self.errors]
        lines.append("Status: VALID" if self.is_valid else "Status: INVALID")
        return "\n".join(lines)


def _is_image_ok(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:  # noqa: BLE001 - any decode error means corrupt
        return False


def validate_dataset(root: str | Path | None, check_integrity: bool = True) -> DatasetReport:
    """Validate folder structure, count images and detect corrupt/unsupported files."""
    if root is None:
        return DatasetReport(root=None, errors=["No dataset found." + DATASET_HELP])
    root = Path(root)
    report = DatasetReport(root=root)
    if not root.is_dir():
        report.errors.append(f"Dataset directory does not exist: {root}" + DATASET_HELP)
        return report

    for split in SPLITS:
        report.counts[split] = {}
        for cls in CLASS_NAMES:
            folder = root / split / cls
            if not folder.is_dir():
                report.missing_dirs.append(str(folder.relative_to(root)))
                report.counts[split][cls] = 0
                continue
            n_ok = 0
            for f in sorted(folder.iterdir()):
                if f.is_dir() or f.name.lower() in IGNORED_FILES or f.name.startswith("."):
                    continue
                if f.suffix.lower() not in ALLOWED_EXTENSIONS:
                    report.unsupported_files.append(str(f.relative_to(root)))
                    continue
                if check_integrity and not _is_image_ok(f):
                    report.corrupt_files.append(str(f.relative_to(root)))
                    continue
                n_ok += 1
            report.counts[split][cls] = n_ok

    if report.missing_dirs:
        report.errors.append(
            "Missing required class folders: " + ", ".join(report.missing_dirs) + ". Expected "
            "chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}."
        )
    for split in ("train", "test"):
        for cls in CLASS_NAMES:
            if report.counts.get(split, {}).get(cls, 0) == 0 and str(Path(split) / cls) not in report.missing_dirs:
                report.errors.append(f"No valid images in {split}/{cls}.")
    if report.corrupt_files:
        report.warnings.append(f"{len(report.corrupt_files)} corrupt image(s) will be excluded.")
    if report.unsupported_files:
        report.warnings.append(f"{len(report.unsupported_files)} unsupported file(s) will be ignored.")
    train = report.counts.get("train", {})
    if train.get("NORMAL") and train.get("PNEUMONIA"):
        ratio = train["PNEUMONIA"] / train["NORMAL"]
        if ratio > 1.5 or ratio < 1 / 1.5:
            report.warnings.append(
                f"Training classes are imbalanced (PNEUMONIA:NORMAL = {ratio:.2f}:1); class weights are recommended."
            )
    if 0 < sum(report.counts.get("val", {}).values()) < 100:
        report.warnings.append(
            "The official val/ split is very small; validation_strategy=patient_split is recommended."
        )
    return report


# --------------------------------------------------------------------------- #
# Indexing & splitting
# --------------------------------------------------------------------------- #
_PERSON_RE = re.compile(r"(person\d+)", re.IGNORECASE)
_IM_RE = re.compile(r"^((?:NORMAL2-)?IM-\d+)", re.IGNORECASE)


def patient_id_from_filename(filename: str, class_name: str) -> str:
    """Best-effort patient identifier, so images of one patient stay in one split.

    PNEUMONIA files look like ``person1_bacteria_1.jpeg``; NORMAL files like
    ``IM-0115-0001.jpeg`` or ``NORMAL2-IM-1427-0001.jpeg``. Unknown patterns fall
    back to the file stem (i.e. one image = one group).
    """
    stem = Path(filename).stem
    match = _PERSON_RE.search(stem) or _IM_RE.search(stem)
    key = match.group(1).lower() if match else stem.lower()
    return f"{class_name}:{key}"


def index_split(root: str | Path, split: str, exclude: set[str] | None = None) -> pd.DataFrame:
    """List the images of one split as a DataFrame with path, label and patient_id."""
    root = Path(root)
    exclude = exclude or set()
    rows = []
    for cls in CLASS_NAMES:
        folder = root / split / cls
        if not folder.is_dir():
            continue
        for f in sorted(folder.iterdir()):
            if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS and not f.name.startswith("."):
                if str(f.relative_to(root)) in exclude:
                    continue
                rows.append(
                    {
                        "path": str(f),
                        "class_name": cls,
                        "label": CLASS_TO_INDEX[cls],
                        "patient_id": patient_id_from_filename(f.name, cls),
                        "source_split": split,
                    }
                )
    return pd.DataFrame(rows, columns=["path", "class_name", "label", "patient_id", "source_split"])


def make_splits(
    root: str | Path,
    strategy: str = "patient_split",
    validation_fraction: float = 0.1,
    seed: int = 42,
    exclude: set[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build train/val/test DataFrames. The original test split is always preserved untouched."""
    from sklearn.model_selection import StratifiedGroupKFold

    train = index_split(root, "train", exclude)
    val = index_split(root, "val", exclude)
    test = index_split(root, "test", exclude)

    if strategy == "official":
        pass
    elif strategy == "patient_split":
        pool = pd.concat([train, val], ignore_index=True)
        n_splits = max(2, int(round(1.0 / validation_fraction)))
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, val_idx = next(splitter.split(pool, pool["label"], groups=pool["patient_id"]))
        train, val = pool.iloc[train_idx].reset_index(drop=True), pool.iloc[val_idx].reset_index(drop=True)
    else:
        raise ValueError(f"Unknown validation_strategy '{strategy}' (use 'patient_split' or 'official')")

    assert_no_leakage({"train": train, "val": val, "test": test})
    return {"train": train, "val": val, "test": test}


def assert_no_leakage(splits: dict[str, pd.DataFrame]) -> None:
    """Fail loudly if any file (or patient, between train and val) appears in two splits."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = set(splits[a]["path"]) & set(splits[b]["path"])
            if shared:
                raise RuntimeError(f"Data leakage: {len(shared)} file(s) shared between {a} and {b}")
    if "train" in splits and "val" in splits:
        shared = set(splits["train"]["patient_id"]) & set(splits["val"]["patient_id"])
        if shared:
            raise RuntimeError(f"Patient leakage: {len(shared)} patient(s) in both train and val")


def compute_class_weights(labels: np.ndarray) -> dict[int, float]:
    """Inverse-frequency class weights (``n / (k * n_c)``)."""
    labels = np.asarray(labels).astype(int)
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    if np.any(counts == 0):
        return {i: 1.0 for i in range(len(CLASS_NAMES))}
    total = counts.sum()
    return {i: float(total / (len(CLASS_NAMES) * c)) for i, c in enumerate(counts)}


# --------------------------------------------------------------------------- #
# tf.data
# --------------------------------------------------------------------------- #
def build_tf_dataset(
    df: pd.DataFrame,
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    training: bool = False,
    augmentation_cfg: dict | None = None,
    seed: int = 42,
):
    """Create a batched, prefetched dataset of (image[0..255], label) pairs.

    Training datasets are shuffled and augmented; evaluation datasets keep a
    deterministic order so predictions line up with ``df`` rows.
    """
    import tensorflow as tf

    if df.empty:
        raise ValueError("Cannot build a dataset from an empty split.")
    image_size = tuple(image_size)
    ds = tf.data.Dataset.from_tensor_slices((df["path"].to_numpy(), df["label"].to_numpy(np.float32)))
    if training:
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (decode_and_resize(p, image_size), y), num_parallel_calls=tf.data.AUTOTUNE,
                deterministic=not training)
    ds = ds.batch(batch_size)
    if training:
        augment = build_augmentation(augmentation_cfg)
        if augment is not None:
            ds = ds.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


# --------------------------------------------------------------------------- #
# Exploration plots
# --------------------------------------------------------------------------- #
def plot_class_distribution(splits: dict[str, pd.DataFrame], out_path: str | Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    rows = [{"split": s, "class": c, "count": int((df["class_name"] == c).sum())}
            for s, df in splits.items() for c in CLASS_NAMES]
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=frame, x="split", y="count", hue="class", palette=["#0f766e", "#1d4ed8"], ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fontsize=9)
    ax.set_title("Class distribution per split")
    ax.set_xlabel("")
    ax.set_ylabel("Images")
    sns.despine()
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_sample_images(df: pd.DataFrame, out_path: str | Path, per_class: int = 4, seed: int = 42):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(CLASS_NAMES), per_class, figsize=(3 * per_class, 6.4))
    for r, cls in enumerate(CLASS_NAMES):
        subset = df[df["class_name"] == cls]
        sample = subset.sample(min(per_class, len(subset)), random_state=seed) if len(subset) else subset
        for c in range(per_class):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(sample):
                with Image.open(sample.iloc[c]["path"]) as img:
                    ax.imshow(img.convert("L"), cmap="gray")
                ax.set_title(cls, fontsize=10, color="#0f766e" if cls == "NORMAL" else "#1d4ed8")
    fig.suptitle("Representative training images")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PneumoVision dataset utility")
    parser.add_argument("--data-dir", help="Path to chest_xray/ (overrides config and env)")
    parser.add_argument("--download", action="store_true", help="Download via kagglehub")
    parser.add_argument("--validate", action="store_true", help="Validate layout and count images")
    parser.add_argument("--explore", action="store_true", help="Save EDA figures to reports/figures")
    parser.add_argument("--skip-integrity", action="store_true", help="Skip per-image corruption check")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.download:
        try:
            root = download_dataset()
        except RuntimeError as exc:
            log.error("%s", exc)
            return 1
    else:
        root = find_dataset_root(args.data_dir or cfg["data"]["data_dir"])

    if not (args.validate or args.explore or args.download):
        parser.print_help()
        return 0

    report = validate_dataset(root, check_integrity=not args.skip_integrity)
    print(report.summary())
    if not report.is_valid:
        return 1

    if args.explore:
        exclude = set(report.corrupt_files)
        splits = make_splits(root, cfg["data"]["validation_strategy"], cfg["data"]["validation_fraction"],
                             cfg["project"]["seed"], exclude)
        fig_dir = resolve_path(cfg["paths"]["reports_dir"]) / "figures"
        print("Saved", plot_class_distribution(splits, fig_dir / "class_distribution.png"))
        print("Saved", plot_sample_images(splits["train"], fig_dir / "sample_images.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
