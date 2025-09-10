
# import os
# import cv2
# import joblib
# import numpy as np
# import pandas as pd
# from PIL import Image, ImageOps
# from tqdm import tqdm
# from joblib import Parallel, delayed
# from sklearn.utils.class_weight import compute_class_weight
# from sklearn.metrics import balanced_accuracy_score

# from sklearn.model_selection import StratifiedKFold, train_test_split
# from sklearn.metrics import (
#     classification_report,
#     accuracy_score,
#     precision_recall_fscore_support
# )
# from sklearn.preprocessing import StandardScaler
# from sklearn.pipeline import Pipeline
# from sklearn.linear_model import SGDClassifier

# # ---------------------------
# # Your modules
# # ---------------------------
# from lbp_effic_module_b import detect_face_and_align, extract_lbp_features

# # ---------------------------
# # Paths and configuration
# # ---------------------------
# REAL_DIR = "/root/liveness/real"
# FAKE_DIR = "/root/liveness/Pictures"

# OUTPUT_DIR = "lbp_sgd_models_combined_5"
# BBOX_DIR = "sgd_texture_analysis_combined_5/bboxes"
# CROP_DIR = "sgd_texture_analysis_combined_5/crops"
# LANDMARK_DIR = "sgd_texture_analysis_combined_5/landmarks"

# SKIPPED_CSV = "sgd_skipped_images_lbp_combined_5.csv"
# TARGET_SIZE = 224
# N_FOLDS = 5
# RANDOM_STATE = 42

# # Incremental training params
# EPOCHS = 3
# BATCH_SIZE = 4096

# # Robust loading / detection params
# MIN_SIDE = 320                        # upscale images whose min(side) < MIN_SIDE
# TRY_ROTATIONS = (0, 1, 2, 3)         # 0°, 90°, 180°, 270°

# # Make sure paths exist
# os.makedirs(OUTPUT_DIR, exist_ok=True)
# os.makedirs(BBOX_DIR, exist_ok=True)
# os.makedirs(CROP_DIR, exist_ok=True)
# os.makedirs(LANDMARK_DIR, exist_ok=True)

# # -------------------------------------------------
# # Helpers: robust load + rotate + upscale
# # -------------------------------------------------
# def imread_with_exif_gray(path: str) -> np.ndarray:
#     """Read image honoring EXIF orientation; return grayscale uint8."""
#     img = Image.open(path)
#     img = ImageOps.exif_transpose(img)  # auto-rotate via EXIF
#     img = img.convert("L")              # grayscale
#     return np.array(img, dtype=np.uint8)

# def ensure_min_side(image_gray: np.ndarray, min_side: int = MIN_SIDE) -> np.ndarray:
#     """Upscale image if its shortest side is below min_side (bicubic)."""
#     h, w = image_gray.shape[:2]
#     if min(h, w) >= min_side:
#         return image_gray
#     scale = float(min_side) / float(min(h, w))
#     new_size = (int(round(w * scale)), int(round(h * scale)))
#     return cv2.resize(image_gray, new_size, interpolation=cv2.INTER_CUBIC)

# def rotate_90n(img: np.ndarray, k: int) -> np.ndarray:
#     """Rotate by 90*k degrees clockwise."""
#     k = k % 4
#     if k == 0: return img
#     if k == 1: return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
#     if k == 2: return cv2.rotate(img, cv2.ROTATE_180)
#     return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

# def robust_detect_face_and_align(image_gray: np.ndarray, fname: str, label_str: str,
#                                  out_dirs, target_size: int, try_rotations=TRY_ROTATIONS):
#     """
#     Try face detection at 0/90/180/270. Returns (aligned, aux, used_k) or (None, None, None).
#     """
#     for k in try_rotations:
#         img_k = rotate_90n(image_gray, k)
#         # tag filename with rotation for saved debug artifacts; training uses features only
#         aligned, aux = detect_face_and_align(img_k, f"r{k}_{fname}", label_str,
#                                              out_dirs, target_size=target_size)
#         if aligned is not None:
#             return aligned, aux, k
#     return None, None, None

# # -------------------------------------------------
# # Dataset gathering
# # -------------------------------------------------
# image_list = []
# for label_dir, label_value in [(REAL_DIR, 1), (FAKE_DIR, 0)]:
#     if not os.path.isdir(label_dir):
#         print(f"[WARN] Directory not found: {label_dir}")
#         continue
#     for fname in os.listdir(label_dir):
#         path = os.path.join(label_dir, fname)
#         if fname.lower().endswith((".jpg", ".jpeg", ".png")):
#             image_list.append((path, fname, label_value))

# if len(image_list) == 0:
#     raise RuntimeError("No images found in REAL_DIR / FAKE_DIR with jpg/png extensions.")

# n_real = sum(1 for _,_,l in image_list if l == 1)
# n_fake = len(image_list) - n_real
# print(f"[INFO] Found {n_real} REAL and {n_fake} FAKE images (total {len(image_list)})")

# # -------------------------------------------------
# # Parallel preprocessing (EXIF, upscale, rotation-robust align + LBP + aux)
# # -------------------------------------------------
# def preprocess_image(path, fname, label):
#     # 1) EXIF-aware read (fallback to cv2 if needed)
#     try:
#         image = imread_with_exif_gray(path)
#     except Exception:
#         image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
#         if image is None:
#             return None, (path, "Image read failed")

#     # 2) Ensure minimum resolution
#     image = ensure_min_side(image, MIN_SIDE)

#     # 3) Robust detect/align over rotations
#     aligned, aux_features, rot_k = robust_detect_face_and_align(
#         image, fname, "real" if label == 1 else "fake",
#         (BBOX_DIR, CROP_DIR, LANDMARK_DIR),
#         target_size=TARGET_SIZE,
#         try_rotations=TRY_ROTATIONS
#     )
#     if aligned is None:
#         return None, (path, "Face align failed (all rotations)")

#     # 4) LBP + aux
#     lbp = extract_lbp_features(aligned)
#     aux = np.ravel(aux_features) if aux_features is not None else np.empty(0, dtype=np.float32)
#     combined = np.concatenate([lbp, aux]).astype(np.float32)
#     return (combined, label, fname), None

# print("[INFO] Preprocessing images (parallel)...")
# results = Parallel(n_jobs=-1)(
#     delayed(preprocess_image)(path, fname, label)
#     for path, fname, label in tqdm(image_list)
# )

# features, labels, filenames, skipped = [], [], [], []
# for res, error in results:
#     if error:
#         skipped.append(error)
#     else:
#         x, y, fn = res
#         features.append(x); labels.append(y); filenames.append(fn)

# pd.DataFrame(skipped, columns=["image_path", "reason"]).to_csv(SKIPPED_CSV, index=False)
# print(f"[INFO] Preprocessing complete. Usable: {len(features)} | Skipped: {len(skipped)}")
# if len(features) == 0:
#     raise RuntimeError("All images were skipped; nothing to train.")

# X = np.asarray(features, dtype=np.float32)
# y = np.asarray(labels, dtype=np.int32)
# filenames = np.asarray(filenames)

# # NEW: compute class weights once for 0/1 labels
# classes_arr = np.array([0, 1], dtype=np.int32)
# cw = compute_class_weight(class_weight="balanced", classes=classes_arr, y=y)
# CLASS_WEIGHT = {0: float(cw[0]), 1: float(cw[1])}
# print(f"[INFO] Class weights: {CLASS_WEIGHT}")
# print(f"[INFO] Feature dimension: {X.shape[1]}")

# # -----------------------------
# # Pipeline builders
# # -----------------------------
# def build_incremental_pipeline(random_state=RANDOM_STATE):
#     """
#     StandardScaler (partial_fit) + SGDClassifier (hinge loss, partial_fit).
#     """
#     clf = SGDClassifier(
#         loss="hinge",
#         alpha=1e-4,
#         penalty="l2",
#         learning_rate="optimal",
#         class_weight=CLASS_WEIGHT,      # dict OK with partial_fit
#         average=True,
#         random_state=random_state,
#         warm_start=False,
#         shuffle=True
#     )
#     pipe = Pipeline([
#         ("scaler", StandardScaler(with_mean=True, with_std=True)),
#         ("clf", clf)
#     ])
#     return pipe

# def incremental_fit(pipe: Pipeline, X_train: np.ndarray, y_train: np.ndarray,
#                     epochs: int = EPOCHS, batch_size: int = BATCH_SIZE,
#                     seed: int = RANDOM_STATE, classes=(0, 1)) -> Pipeline:
#     """
#     Train the pipeline incrementally using partial_fit on scaler and classifier.
#     """
#     rng = np.random.default_rng(seed)
#     n = len(X_train)
#     classes = np.asarray(classes, dtype=np.int32)

#     for epoch in range(epochs):
#         idx = rng.permutation(n)
#         for start in range(0, n, batch_size):
#             end = min(start + batch_size, n)
#             b = idx[start:end]
#             Xb, yb = X_train[b], y_train[b]

#             # Update scaler then classifier
#             pipe.named_steps["scaler"].partial_fit(Xb)
#             Xb_scaled = pipe.named_steps["scaler"].transform(Xb)
#             pipe.named_steps["clf"].partial_fit(Xb_scaled, yb, classes=classes)

#     return pipe

# # -------------------------------------------------------
# # K-Fold evaluation: estimate performance (no model saves)
# # -------------------------------------------------------
# print(f"[INFO] Running Stratified {N_FOLDS}-Fold CV to estimate performance (no per-fold model files).")

# skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

# fold_metrics = []
# for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
#     print(f"\n[INFO] Fold {fold}")
#     X_train, y_train = X[train_idx], y[train_idx]
#     X_val,   y_val   = X[val_idx],   y[val_idx]

#     # Train incrementally on this fold's train split
#     pipe = build_incremental_pipeline()
#     pipe = incremental_fit(pipe, X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE)

#     # Evaluate on validation split
#     X_val_scaled = pipe.named_steps["scaler"].transform(X_val)
#     preds = pipe.named_steps["clf"].predict(X_val_scaled)
#     scores = pipe.named_steps["clf"].decision_function(X_val_scaled)

#     # Balanced accuracy (good under imbalance)
#     bal_acc = balanced_accuracy_score(y_val, preds)

#     # Save predictions for analysis (but NOT the model)
#     pred_labels = np.where(preds == 1, "REAL", "FAKE")
#     true_labels = np.where(y_val == 1, "REAL", "FAKE")
#     df_pred = pd.DataFrame({
#         "image_name": filenames[val_idx],
#         "actual_label": true_labels,
#         "predicted_label": pred_labels,
#         "decision_score": scores
#     })
#     df_pred.to_csv(os.path.join(OUTPUT_DIR, f"sgd_predictions_fold_{fold}_combined_5.csv"), index=False)

#     # Save classification report text
#     report_txt = classification_report(y_val, preds, labels=[0, 1],
#                                        target_names=["FAKE", "REAL"], zero_division=0)
#     with open(os.path.join(OUTPUT_DIR, f"sgd_classification_report_fold_{fold}_combined_5.txt"), "w") as f:
#         f.write(report_txt)
#     print(report_txt)

#     # Numeric metrics to aggregate
#     acc = accuracy_score(y_val, preds)
#     prec, rec, f1, _ = precision_recall_fscore_support(y_val, preds, average="macro", zero_division=0)
#     fold_metrics.append({
#         "fold": fold,
#         "accuracy": acc,
#         "balanced_accuracy": bal_acc,
#         "macro_precision": prec,
#         "macro_recall": rec,
#         "macro_f1": f1,
#         "n_val": len(y_val)
#     })

# # Save and print averaged metrics across folds
# df_metrics = pd.DataFrame(fold_metrics)
# df_metrics.to_csv(os.path.join(OUTPUT_DIR, "sgd_averaged_metrics_per_fold.csv"), index=False)

# avg_row = {
#     "fold": "mean",
#     "accuracy": df_metrics["accuracy"].mean(),
#     "balanced_accuracy": df_metrics["balanced_accuracy"].mean(),
#     "macro_precision": df_metrics["macro_precision"].mean(),
#     "macro_recall": df_metrics["macro_recall"].mean(),
#     "macro_f1": df_metrics["macro_f1"].mean(),
#     "n_val": df_metrics["n_val"].sum()
# }
# with open(os.path.join(OUTPUT_DIR, "sgd_summary.txt"), "w") as f:
#     f.write("Cross-Validation Averaged Metrics\n")
#     f.write("--------------------------------\n")
#     for k, v in avg_row.items():
#         f.write(f"{k}: {v}\n")

# print("\n[INFO] Cross-Validation (averaged) metrics:")
# for k, v in avg_row.items():
#     print(f"  {k}: {v}")

# # -------------------------------------------------------
# # Final consolidated model: train on ALL data incrementally
# # -------------------------------------------------------
# print("\n[INFO] Training final consolidated incremental model on ALL data...")
# final_model_path = os.path.join(OUTPUT_DIR, "lbp_sgd_incremental.pkl")

# final_pipe = build_incremental_pipeline()
# final_pipe = incremental_fit(final_pipe, X, y, epochs=EPOCHS, batch_size=BATCH_SIZE)
# joblib.dump(final_pipe, final_model_path)

# print(f"[INFO] Saved final deployable model → {final_model_path}")

# # -------------------------------------------------------
# # Optional: quick sanity check split (prints only)
# # -------------------------------------------------------
# try:
#     X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
#     sanity = build_incremental_pipeline()
#     sanity = incremental_fit(sanity, X_tr, y_tr, epochs=max(1, EPOCHS // 2), batch_size=BATCH_SIZE)
#     X_te_scaled = sanity.named_steps["scaler"].transform(X_te)
#     preds_te = sanity.named_steps["clf"].predict(X_te_scaled)
#     print("\n[INFO] Sanity split report (20% holdout):")
#     print(classification_report(y_te, preds_te, target_names=["FAKE", "REAL"]))
# except Exception as e:
#     print(f"[WARN] Sanity split failed: {e}")

# print(f"[INFO] Saved final deployable model → {final_model_path}")

# # -------------------------------------------------------
# # Utility: update the saved model later with NEW data
# # -------------------------------------------------------
# def update_saved_incremental_model(model_path: str, X_new: np.ndarray, y_new: np.ndarray):
#     """
#     Load an existing incremental model and update it with new batches.
#     Use the same preprocessed features (LBP+aux), dtype float32/int32.
#     """
#     if not os.path.exists(model_path):
#         raise FileNotFoundError(f"Model not found: {model_path}")

#     pipe = joblib.load(model_path)
#     pipe.named_steps["scaler"].partial_fit(X_new)
#     Xn_scaled = pipe.named_steps["scaler"].transform(X_new)
#     pipe.named_steps["clf"].partial_fit(Xn_scaled, y_new)
#     joblib.dump(pipe, model_path)
#     print(f"[INFO] Updated model saved → {model_path}")
#!/usr/bin/env python3
import os
import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm
from joblib import Parallel, delayed
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import balanced_accuracy_score

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_recall_fscore_support
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import SGDClassifier

# ---------------------------
# Your modules
# ---------------------------
from lbp_effic_module_b import detect_face_and_align, extract_lbp_features

# ---------------------------
# Paths and configuration
# ---------------------------
REAL_DIR = "/root/liveness/real"
FAKE_DIR = "/root/liveness/Pictures"

OUTPUT_DIR = "lbp_sgd_models_combined_5_90"
BBOX_DIR = "sgd_texture_analysis_combined_5_90/bboxes"
CROP_DIR = "sgd_texture_analysis_combined_5_90/crops"
LANDMARK_DIR = "sgd_texture_analysis_combined_5_90/landmarks"

SKIPPED_CSV = "sgd_skipped_images_lbp_combined_5_90.csv"
TARGET_SIZE = 224
N_FOLDS = 5
RANDOM_STATE = 42

# Incremental training params
EPOCHS = 3
BATCH_SIZE = 4096

# Robust loading / detection params
MIN_SIDE = 256                        # upscale images whose min(side) < MIN_SIDE
TRY_ROTATIONS = (0, 1, 2, 3)         # 0°, 90°, 180°, 270°
FAKE_FIRST_ROTATIONS = (1, 0, 2, 3)  # <<< NEW: for FAKE, try 90° first

# Make sure paths exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(BBOX_DIR, exist_ok=True)
os.makedirs(CROP_DIR, exist_ok=True)
os.makedirs(LANDMARK_DIR, exist_ok=True)

# -------------------------------------------------
# Helpers: robust load + rotate + upscale
# -------------------------------------------------
def imread_with_exif_gray(path: str) -> np.ndarray:
    """Read image honoring EXIF orientation; return grayscale uint8."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # auto-rotate via EXIF
    img = img.convert("L")              # grayscale
    return np.array(img, dtype=np.uint8)

def ensure_min_side(image_gray: np.ndarray, min_side: int = MIN_SIDE) -> np.ndarray:
    """Upscale image if its shortest side is below min_side (bicubic)."""
    h, w = image_gray.shape[:2]
    if min(h, w) >= min_side:
        return image_gray
    scale = float(min_side) / float(min(h, w))
    new_size = (int(round(w * scale)), int(round(h * scale)))
    return cv2.resize(image_gray, new_size, interpolation=cv2.INTER_CUBIC)

def rotate_90n(img: np.ndarray, k: int) -> np.ndarray:
    """Rotate by 90*k degrees clockwise."""
    k = k % 4
    if k == 0: return img
    if k == 1: return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == 2: return cv2.rotate(img, cv2.ROTATE_180)
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

def robust_detect_face_and_align(image_gray: np.ndarray, fname: str, label_str: str,
                                 out_dirs, target_size: int, try_rotations=TRY_ROTATIONS):
    """
    Try face detection at 0/90/180/270. Returns (aligned, aux, used_k) or (None, None, None).
    """
    for k in try_rotations:
        img_k = rotate_90n(image_gray, k)
        # tag filename with rotation for saved debug artifacts; training uses features only
        aligned, aux = detect_face_and_align(img_k, f"r{k}_{fname}", label_str,
                                             out_dirs, target_size=target_size)
        if aligned is not None:
            return aligned, aux, k
    return None, None, None

# -------------------------------------------------
# Dataset gathering
# -------------------------------------------------
image_list = []
for label_dir, label_value in [(REAL_DIR, 1), (FAKE_DIR, 0)]:
    if not os.path.isdir(label_dir):
        print(f"[WARN] Directory not found: {label_dir}")
        continue
    for fname in os.listdir(label_dir):
        path = os.path.join(label_dir, fname)
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            image_list.append((path, fname, label_value))

if len(image_list) == 0:
    raise RuntimeError("No images found in REAL_DIR / FAKE_DIR with jpg/png extensions.")

n_real = sum(1 for _,_,l in image_list if l == 1)
n_fake = len(image_list) - n_real
print(f"[INFO] Found {n_real} REAL and {n_fake} FAKE images (total {len(image_list)})")

# -------------------------------------------------
# Parallel preprocessing (EXIF, upscale, rotation-robust align + LBP + aux)
# -------------------------------------------------
def preprocess_image(path, fname, label):
    # 1) EXIF-aware read (fallback to cv2 if needed)
    try:
        image = imread_with_exif_gray(path)
    except Exception:
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None, (path, "Image read failed")

    # 2) Ensure minimum resolution
    image = ensure_min_side(image, MIN_SIDE)

    # 3) Choose rotation order: FAKE first tries 90°
    rotation_order = FAKE_FIRST_ROTATIONS if label == 0 else TRY_ROTATIONS

    # 4) Robust detect/align over chosen rotations
    aligned, aux_features, rot_k = robust_detect_face_and_align(
        image, fname, "real" if label == 1 else "fake",
        (BBOX_DIR, CROP_DIR, LANDMARK_DIR),
        target_size=TARGET_SIZE,
        try_rotations=rotation_order
    )
    if aligned is None:
        return None, (path, "Face align failed (all rotations)")

    # 5) LBP + aux
    lbp = extract_lbp_features(aligned)
    aux = np.ravel(aux_features) if aux_features is not None else np.empty(0, dtype=np.float32)
    combined = np.concatenate([lbp, aux]).astype(np.float32)
    return (combined, label, fname), None

print("[INFO] Preprocessing images (parallel)...")
results = Parallel(n_jobs=-1)(
    delayed(preprocess_image)(path, fname, label)
    for path, fname, label in tqdm(image_list)
)

features, labels, filenames, skipped = [], [], [], []
for res, error in results:
    if error:
        skipped.append(error)
    else:
        x, y, fn = res
        features.append(x); labels.append(y); filenames.append(fn)

pd.DataFrame(skipped, columns=["image_path", "reason"]).to_csv(SKIPPED_CSV, index=False)
print(f"[INFO] Preprocessing complete. Usable: {len(features)} | Skipped: {len(skipped)}")
if len(features) == 0:
    raise RuntimeError("All images were skipped; nothing to train.")

X = np.asarray(features, dtype=np.float32)
y = np.asarray(labels, dtype=np.int32)
filenames = np.asarray(filenames)

# NEW: compute class weights once for 0/1 labels
classes_arr = np.array([0, 1], dtype=np.int32)
cw = compute_class_weight(class_weight="balanced", classes=classes_arr, y=y)
CLASS_WEIGHT = {0: float(cw[0]), 1: float(cw[1])}
print(f"[INFO] Class weights: {CLASS_WEIGHT}")
print(f"[INFO] Feature dimension: {X.shape[1]}")

# -----------------------------
# Pipeline builders
# -----------------------------
def build_incremental_pipeline(random_state=RANDOM_STATE):
    """
    StandardScaler (partial_fit) + SGDClassifier (hinge loss, partial_fit).
    """
    clf = SGDClassifier(
        loss="hinge",
        alpha=1e-4,
        penalty="l2",
        learning_rate="optimal",
        class_weight=CLASS_WEIGHT,      # dict OK with partial_fit
        average=True,
        random_state=random_state,
        warm_start=False,
        shuffle=True
    )
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", clf)
    ])
    return pipe

def incremental_fit(pipe: Pipeline, X_train: np.ndarray, y_train: np.ndarray,
                    epochs: int = EPOCHS, batch_size: int = BATCH_SIZE,
                    seed: int = RANDOM_STATE, classes=(0, 1)) -> Pipeline:
    """
    Train the pipeline incrementally using partial_fit on scaler and classifier.
    """
    rng = np.random.default_rng(seed)
    n = len(X_train)
    classes = np.asarray(classes, dtype=np.int32)

    for epoch in range(epochs):
        idx = rng.permutation(n)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b = idx[start:end]
            Xb, yb = X_train[b], y_train[b]

            # Update scaler then classifier
            pipe.named_steps["scaler"].partial_fit(Xb)
            Xb_scaled = pipe.named_steps["scaler"].transform(Xb)
            pipe.named_steps["clf"].partial_fit(Xb_scaled, yb, classes=classes)

    return pipe

# -------------------------------------------------------
# K-Fold evaluation: estimate performance (no model saves)
# -------------------------------------------------------
print(f"[INFO] Running Stratified {N_FOLDS}-Fold CV to estimate performance (no per-fold model files).")

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

fold_metrics = []
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    print(f"\n[INFO] Fold {fold}")
    X_train, y_train = X[train_idx], y[train_idx]
    X_val,   y_val   = X[val_idx],   y[val_idx]

    # Train incrementally on this fold's train split
    pipe = build_incremental_pipeline()
    pipe = incremental_fit(pipe, X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE)

    # Evaluate on validation split
    X_val_scaled = pipe.named_steps["scaler"].transform(X_val)
    preds = pipe.named_steps["clf"].predict(X_val_scaled)
    scores = pipe.named_steps["clf"].decision_function(X_val_scaled)

    # Balanced accuracy (good under imbalance)
    bal_acc = balanced_accuracy_score(y_val, preds)

    # Save predictions for analysis (but NOT the model)
    pred_labels = np.where(preds == 1, "REAL", "FAKE")
    true_labels = np.where(y_val == 1, "REAL", "FAKE")
    df_pred = pd.DataFrame({
        "image_name": filenames[val_idx],
        "actual_label": true_labels,
        "predicted_label": pred_labels,
        "decision_score": scores
    })
    df_pred.to_csv(os.path.join(OUTPUT_DIR, f"sgd_predictions_fold_{fold}_combined_5_90.csv"), index=False)

    # Save classification report text
    report_txt = classification_report(y_val, preds, labels=[0, 1],
                                       target_names=["FAKE", "REAL"], zero_division=0)
    with open(os.path.join(OUTPUT_DIR, f"sgd_classification_report_fold_{fold}_combined_5_90.txt"), "w") as f:
        f.write(report_txt)
    print(report_txt)

    # Numeric metrics to aggregate
    acc = accuracy_score(y_val, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(y_val, preds, average="macro", zero_division=0)
    fold_metrics.append({
        "fold": fold,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": prec,
        "macro_recall": rec,
        "macro_f1": f1,
        "n_val": len(y_val)
    })

# Save and print averaged metrics across folds
df_metrics = pd.DataFrame(fold_metrics)
df_metrics.to_csv(os.path.join(OUTPUT_DIR, "sgd_averaged_metrics_per_fold_5_90.csv"), index=False)

avg_row = {
    "fold": "mean",
    "accuracy": df_metrics["accuracy"].mean(),
    "balanced_accuracy": df_metrics["balanced_accuracy"].mean(),
    "macro_precision": df_metrics["macro_precision"].mean(),
    "macro_recall": df_metrics["macro_recall"].mean(),
    "macro_f1": df_metrics["macro_f1"].mean(),
    "n_val": df_metrics["n_val"].sum()
}
with open(os.path.join(OUTPUT_DIR, "sgd_summary_5_90.txt"), "w") as f:
    f.write("Cross-Validation Averaged Metrics\n")
    f.write("--------------------------------\n")
    for k, v in avg_row.items():
        f.write(f"{k}: {v}\n")

print("\n[INFO] Cross-Validation (averaged) metrics:")
for k, v in avg_row.items():
    print(f"  {k}: {v}")

# -------------------------------------------------------
# Final consolidated model: train on ALL data incrementally
# -------------------------------------------------------
print("\n[INFO] Training final consolidated incremental model on ALL data...")
final_model_path = os.path.join(OUTPUT_DIR, "lbp_sgd_incremental.pkl")

final_pipe = build_incremental_pipeline()
final_pipe = incremental_fit(final_pipe, X, y, epochs=EPOCHS, batch_size=BATCH_SIZE)
joblib.dump(final_pipe, final_model_path)

print(f"[INFO] Saved final deployable model → {final_model_path}")

# -------------------------------------------------------
# Optional: quick sanity check split (prints only)
# -------------------------------------------------------
try:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    sanity = build_incremental_pipeline()
    sanity = incremental_fit(sanity, X_tr, y_tr, epochs=max(1, EPOCHS // 2), batch_size=BATCH_SIZE)
    X_te_scaled = sanity.named_steps["scaler"].transform(X_te)
    preds_te = sanity.named_steps["clf"].predict(X_te_scaled)
    print("\n[INFO] Sanity split report (20% holdout):")
    print(classification_report(y_te, preds_te, target_names=["FAKE", "REAL"]))
except Exception as e:
    print(f"[WARN] Sanity split failed: {e}")

print(f"[INFO] Saved final deployable model → {final_model_path}")

# -------------------------------------------------------
# Utility: update the saved model later with NEW data
# -------------------------------------------------------
def update_saved_incremental_model(model_path: str, X_new: np.ndarray, y_new: np.ndarray):
    """
    Load an existing incremental model and update it with new batches.
    Use the same preprocessed features (LBP+aux), dtype float32/int32.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    pipe = joblib.load(model_path)
    pipe.named_steps["scaler"].partial_fit(X_new)
    Xn_scaled = pipe.named_steps["scaler"].transform(X_new)
    pipe.named_steps["clf"].partial_fit(Xn_scaled, y_new)
    joblib.dump(pipe, model_path)
    print(f"[INFO] Updated model saved → {model_path}")
