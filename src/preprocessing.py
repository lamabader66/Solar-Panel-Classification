"""
Shared preprocessing utilities for the Solar Panel Classification project.

Written by Role 2 (Preprocessing). Every model notebook (03, 04, 05) should
import from here so that all models see EXACTLY the same images, labels,
resizing and normalization.

Typical use in another notebook:

    import sys; sys.path.append("..")          # from inside notebooks/
    from src.preprocessing import load_split, load_split_arrays, make_tf_dataset

    train_df = load_split("train")             # the shared, fixed split
    X_train, y_train = load_split_arrays("train")   # uint8 images, 224x224x3
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# --------------------------------------------------------------------------
# Global settings - change them here only, never inside a model notebook.
# --------------------------------------------------------------------------
SEED = 42
IMG_SIZE = (224, 224)        # CNN / MobileNetV2 input size
HOG_SIZE = (128, 128)        # image size used for HOG features (Model A)
VAL_FRAC = 0.15
TEST_FRAC = 0.15
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".mpo", ".jfif"}

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = REPO_ROOT / "data" / "splits"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"


# --------------------------------------------------------------------------
# 1. Finding the data and building an inventory
# --------------------------------------------------------------------------
def find_data_dir(search_root: Path | str | None = None, min_classes: int = 2) -> Path:
    """Return the folder whose sub-folders are the class folders.

    Looks under <repo>/data by default, so it works whether the Kaggle
    archive was unzipped as data/raw/Faulty_solar_panel/... or data/raw/...
    """
    root = Path(search_root) if search_root else REPO_ROOT / "data"
    candidates = []
    for d in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        if d.name in {"splits", "processed"} or "processed" in d.parts:
            continue
        subdirs = [s for s in d.iterdir() if s.is_dir()]
        with_imgs = [s for s in subdirs
                     if any(f.suffix.lower() in IMG_EXTS for f in s.iterdir() if f.is_file())]
        if len(with_imgs) >= min_classes:
            candidates.append((len(with_imgs), d))
    if not candidates:
        raise FileNotFoundError(
            f"No class folders with images found under {root}. "
            "Download the Kaggle dataset and unzip it into data/raw/.")
    return max(candidates, key=lambda t: t[0])[1]


def build_inventory(data_dir: Path | str) -> pd.DataFrame:
    """One row per image: filepath (relative to repo root), label."""
    data_dir = Path(data_dir)
    rows = []
    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        for f in sorted(class_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                rows.append({"filepath": _rel(f), "label": class_dir.name})
    return pd.DataFrame(rows)


def _rel(path: Path) -> str:
    """Path relative to the repo root, with forward slashes (works on Windows too)."""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(path).resolve().as_posix()


def abs_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p


# --------------------------------------------------------------------------
# 2. Duplicate handling (must happen BEFORE the split)
# --------------------------------------------------------------------------
def sha256_of(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(abs_path(str(path)), "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def add_hashes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sha256"] = [sha256_of(p) for p in df["filepath"]]
    return df


def duplicate_report(df: pd.DataFrame) -> pd.DataFrame:
    """Only the rows that belong to a duplicate group, with group info."""
    counts = df.groupby("sha256")["filepath"].transform("count")
    dups = df[counts > 1].copy()
    n_classes = dups.groupby("sha256")["label"].transform("nunique")
    dups["group_size"] = counts[counts > 1]
    dups["classes_in_group"] = dups.groupby("sha256")["label"].transform(
        lambda s: " | ".join(sorted(set(s))))
    dups["cross_class"] = n_classes > 1
    return dups.sort_values(["sha256", "filepath"]).reset_index(drop=True)


def resolve_duplicates(df: pd.DataFrame, manual_labels: dict | None = None):
    """Keep exactly one copy of each identical image.

    Rules
    -----
    * Same image, same class        -> keep the first copy, drop the rest.
    * Same image, different classes -> the label is ambiguous. By default
      ALL copies are removed. After looking at the image you can instead
      assign it a single class with manual_labels = {sha256: "ClassName"}
      (a prefix of the hash such as its first 12 characters also works).

    Returns (clean_df, log_df). log_df records the decision for every image
    that was in a duplicate group, so the choice is documented for the report.
    """
    manual_labels = manual_labels or {}
    keep_rows, log = [], []

    def manual_for(sha):
        for k, v in manual_labels.items():
            if sha.startswith(k):
                return v
        return None

    for sha, grp in df.groupby("sha256", sort=False):
        grp = grp.sort_values("filepath")
        if len(grp) == 1:
            keep_rows.append(grp.iloc[0])
            continue
        labels = sorted(grp["label"].unique())
        chosen = manual_for(sha)
        if len(labels) == 1:
            keep = grp.iloc[0]
            decision, reason = "keep_one", "identical copies in the same class"
        elif chosen is not None:
            if chosen not in labels:
                raise ValueError(f"manual label {chosen!r} for {sha[:12]} is not one of {labels}")
            keep = grp[grp["label"] == chosen].iloc[0]
            decision, reason = "keep_one_manual", f"cross-class; team chose {chosen}"
        else:
            keep = None
            decision, reason = "removed_conflict", "same image filed under " + ", ".join(labels)
        if keep is not None:
            keep_rows.append(keep)
        for _, r in grp.iterrows():
            kept = keep is not None and r["filepath"] == keep["filepath"]
            log.append({"sha256": sha, "filepath": r["filepath"], "label": r["label"],
                        "action": "kept" if kept else "dropped",
                        "group_decision": decision, "reason": reason})

    clean = pd.DataFrame(keep_rows).reset_index(drop=True)
    return clean, pd.DataFrame(log)


# --------------------------------------------------------------------------
# 3. Label encoding
# --------------------------------------------------------------------------
def make_label_map(labels) -> dict:
    """Alphabetical class -> integer id. Fixed and saved, so every model agrees."""
    return {name: i for i, name in enumerate(sorted(set(labels)))}


# --------------------------------------------------------------------------
# 4. Stratified train / validation / test split
# --------------------------------------------------------------------------
def stratified_split(df: pd.DataFrame, val_frac=VAL_FRAC, test_frac=TEST_FRAC, seed=SEED):
    from sklearn.model_selection import train_test_split
    train_val, test = train_test_split(df, test_size=test_frac,
                                       stratify=df["label"], random_state=seed)
    val_rel = val_frac / (1 - test_frac)
    train, val = train_test_split(train_val, test_size=val_rel,
                                  stratify=train_val["label"], random_state=seed)
    return (train.sort_values("filepath").reset_index(drop=True),
            val.sort_values("filepath").reset_index(drop=True),
            test.sort_values("filepath").reset_index(drop=True))


def check_no_leakage(train, val, test):
    """Raise if any image (by content hash) appears in two splits."""
    s = {n: set(d["sha256"]) for n, d in [("train", train), ("val", val), ("test", test)]}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = s[a] & s[b]
        if overlap:
            raise AssertionError(f"{len(overlap)} identical images in both {a} and {b}")
    return True


def compute_class_weights(y, n_classes: int) -> dict:
    """'balanced' weights from the TRAINING labels: n_samples / (n_classes * count)."""
    counts = np.bincount(np.asarray(y), minlength=n_classes)
    return {i: float(len(y) / (n_classes * c)) for i, c in enumerate(counts) if c > 0}


def save_split(train, val, test, label_map, split_dir: Path = SPLIT_DIR):
    split_dir.mkdir(parents=True, exist_ok=True)
    cols = ["filepath", "label", "label_id", "sha256"]
    for name, d in [("train", train), ("val", val), ("test", test)]:
        d[cols].to_csv(split_dir / f"{name}.csv", index=False)
    (split_dir / "label_map.json").write_text(json.dumps(label_map, indent=2))
    weights = compute_class_weights(train["label_id"], len(label_map))
    (split_dir / "class_weights.json").write_text(json.dumps(weights, indent=2))


# --------------------------------------------------------------------------
# 5. Loading the shared split (used by Model A, Model B and Evaluation)
# --------------------------------------------------------------------------
def load_split(name: str, split_dir: Path = SPLIT_DIR) -> pd.DataFrame:
    """name is 'train', 'val' or 'test'."""
    return pd.read_csv(split_dir / f"{name}.csv")


def load_label_map(split_dir: Path = SPLIT_DIR) -> dict:
    return json.loads((split_dir / "label_map.json").read_text())


def load_class_weights(split_dir: Path = SPLIT_DIR) -> dict:
    return {int(k): v for k, v in json.loads((split_dir / "class_weights.json").read_text()).items()}


# --------------------------------------------------------------------------
# 6. Reading and resizing one image
# --------------------------------------------------------------------------
def load_image(path, size=IMG_SIZE) -> np.ndarray:
    """Open any format (JPEG, PNG, MPO, RGBA ...) and return uint8 RGB, size x size.

    * exif_transpose: phone photos are stored sideways with a rotation tag.
    * MPO files: only the first frame is used.
    * RGBA / palette PNGs: transparent areas become white instead of black.
    * Resize uses bilinear filtering straight to the target size.
    """
    with Image.open(abs_path(str(path))) as im:
        im.seek(0)
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB").resize(size, Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def load_split_arrays(name: str, size=IMG_SIZE, split_dir: Path = SPLIT_DIR):
    """All images of one split as (X uint8 [N, H, W, 3], y int [N]).

    Kept as uint8 to save memory (869 images x 224x224x3 is about 130 MB);
    normalization happens later, inside make_tf_dataset or normalize().
    """
    df = load_split(name, split_dir)
    X = np.stack([load_image(p, size) for p in df["filepath"]])
    y = df["label_id"].to_numpy()
    return X, y


# --------------------------------------------------------------------------
# 7. Normalization
# --------------------------------------------------------------------------
def normalize(X, mode: str = "0-1") -> np.ndarray:
    """mode='0-1'      -> pixels / 255            (custom CNN)
       mode='mobilenet'-> pixels / 127.5 - 1      ([-1, 1], what MobileNetV2 expects)
    """
    X = np.asarray(X, dtype=np.float32)
    if mode == "0-1":
        return X / 255.0
    if mode == "mobilenet":
        return X / 127.5 - 1.0
    raise ValueError("mode must be '0-1' or 'mobilenet'")


# --------------------------------------------------------------------------
# 8. Data augmentation (TRAINING SET ONLY) and tf.data pipelines
# --------------------------------------------------------------------------
def get_augmentation(seed: int = SEED):
    """Mild, realistic augmentation for solar panel photos.

    Works on images already scaled to [0, 1]. Horizontal flips and small
    rotations/zooms mimic different camera positions; brightness/contrast
    mimic different lighting. No vertical flips: snow and bird droppings
    have a natural orientation.
    """
    import tensorflow as tf
    from tensorflow.keras import layers
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomRotation(0.05, fill_mode="reflect", seed=seed),
        layers.RandomZoom(0.10, fill_mode="reflect", seed=seed),
        layers.RandomBrightness(0.10, value_range=(0.0, 1.0), seed=seed),
        layers.RandomContrast(0.10, seed=seed),
    ], name="augmentation")


def make_tf_dataset(X_uint8, y, training: bool, batch_size: int = 32,
                    norm: str = "0-1", seed: int = SEED):
    """tf.data pipeline. Augmentation is applied ONLY when training=True.

    Use training=True for the train split and training=False for val/test.
    """
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((X_uint8, y))
    if training:
        ds = ds.shuffle(len(y), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda x, t: (tf.cast(x, tf.float32) / 255.0, t),
                num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        aug = get_augmentation(seed)
        ds = ds.batch(batch_size).map(
            lambda x, t: (tf.clip_by_value(aug(x, training=True), 0.0, 1.0), t),
            num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.batch(batch_size)
    if norm == "mobilenet":
        ds = ds.map(lambda x, t: (x * 2.0 - 1.0, t))
    return ds.prefetch(tf.data.AUTOTUNE)


# --------------------------------------------------------------------------
# 9. Hand-crafted features for Model A (SVM / Random Forest)
# --------------------------------------------------------------------------
def hog_features(img_rgb: np.ndarray, size=HOG_SIZE) -> np.ndarray:
    """HOG on a grayscale 128x128 image: 9 orientations, 16x16-pixel cells,
    2x2-cell blocks -> 7 x 7 blocks x 36 = 1764 numbers describing edges/shape
    (cracks, broken glass, snow edges)."""
    from skimage.feature import hog
    from skimage.color import rgb2gray
    from skimage.transform import resize
    gray = rgb2gray(img_rgb)
    if gray.shape != size:
        gray = resize(gray, size, anti_aliasing=True)
    return hog(gray, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys").astype(np.float32)


def color_hist_features(img_rgb: np.ndarray, bins: int = 16) -> np.ndarray:
    """HSV colour histogram (3 x 16 = 48 numbers). HOG ignores colour, but
    colour is what separates Dusty, Bird-drop and Snow-Covered from Clean."""
    from skimage.color import rgb2hsv
    hsv = rgb2hsv(img_rgb)
    feats = [np.histogram(hsv[..., c], bins=bins, range=(0, 1), density=False)[0]
             for c in range(3)]
    f = np.concatenate(feats).astype(np.float32)
    return f / f.sum() * 3          # each channel's histogram sums to 1


def extract_features(df: pd.DataFrame, size=HOG_SIZE):
    """Returns (X_hog [N,1764], X_color [N,48], y [N])."""
    hogs, cols = [], []
    for p in df["filepath"]:
        img = load_image(p, size)
        hogs.append(hog_features(img, size))
        cols.append(color_hist_features(img))
    return np.stack(hogs), np.stack(cols), df["label_id"].to_numpy()


def load_features(path: Path | str = PROCESSED_DIR / "hog_features.npz"):
    """For Model A: d = load_features(); d['X_hog_train'], d['y_train'], ..."""
    return dict(np.load(path, allow_pickle=False))
