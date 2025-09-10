# import os
# import cv2
# import numpy as np
# import mediapipe as mp
# import logging
# from skimage.feature import local_binary_pattern

# # -------------------------------
# # Optional GPU acceleration
# # -------------------------------
# USE_GPU = False
# try:
#     import cupy as cp
#     USE_GPU = True
#     print("[INFO] ? CuPy GPU arrays enabled for processing")
# except ImportError:
#     import numpy as cp
#     USE_GPU = False
#     print("[INFO] ? CuPy not available, using CPU numpy arrays")

# # -------------------------------
# # Setup logging
# # -------------------------------
# logging.basicConfig(level=logging.INFO)
# SKIPPED_DIR = "texture_analysis/skipped"
# os.makedirs(SKIPPED_DIR, exist_ok=True)

# # Mediapipe models
# mp_face_detection = mp.solutions.face_detection
# mp_face_mesh = mp.solutions.face_mesh

# # -------------------------------
# # Face Detection and Alignment
# # -------------------------------
# def detect_face_and_align(image, filename, label, output_dirs, target_size=224):
#     bbox_dir, crop_dir, landmark_dir = output_dirs
#     os.makedirs(os.path.join(bbox_dir, label), exist_ok=True)
#     os.makedirs(os.path.join(crop_dir, label), exist_ok=True)
#     os.makedirs(os.path.join(landmark_dir, label), exist_ok=True)

#     try:
#         image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

#         with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as face_detector:
#             results = face_detector.process(image_rgb)
#             if not results.detections:
#                 raise ValueError("No face detected")

#             detection = results.detections[0]
#             bboxC = detection.location_data.relative_bounding_box
#             h, w = image.shape[:2]
#             x, y, bw, bh = bboxC.xmin, bboxC.ymin, bboxC.width, bboxC.height

#             # Expand with margin
#             x1 = int((x - 0.3 * bw) * w)
#             y1 = int((y - 0.3 * bh) * h)
#             x2 = int((x + 1.3 * bw) * w)
#             y2 = int((y + 1.3 * bh) * h)

#             x1, y1 = max(0, x1), max(0, y1)
#             x2, y2 = min(w, x2), min(h, y2)

#             crop = image[y1:y2, x1:x2]
#             if crop.size == 0:
#                 raise ValueError("Invalid crop size")

#             aligned = cv2.resize(crop, (target_size, target_size))

#             # Save bbox
#             with open(os.path.join(bbox_dir, label, filename.replace(".jpg", ".txt")), "w") as f:
#                 f.write(f"{x1},{y1},{x2},{y2}")

#             # Save crop
#             cv2.imwrite(os.path.join(crop_dir, label, filename), aligned)

#             # Dummy landmark file
#             with open(os.path.join(landmark_dir, label, filename.replace(".jpg", ".txt")), "w") as f:
#                 f.write("")

#             # Auxiliary features
#             cx = (x1 + x2) / (2 * w)
#             cy = (y1 + y2) / (2 * h)
#             aux_features = [cx, cy]

#             return aligned, aux_features

#     except Exception as e:
#         skipped_path = os.path.join(SKIPPED_DIR, f"{label}_{filename}")
#         cv2.imwrite(skipped_path, image)
#         logging.error(f"[SKIP] {filename}: {str(e)}")
#         return None, None

# # -------------------------------
# # Optimized LBP Feature Extraction
# # -------------------------------
# def extract_lbp_features(image, radius=3, grid_size=(7, 7)):
#     try:
#         h, w = image.shape
#         cell_h, cell_w = max(1, h // grid_size[0]), max(1, w // grid_size[1])
#         features = []

#         img_arr = cp.asarray(image) if USE_GPU else image

#         for i in range(grid_size[0]):
#             for j in range(grid_size[1]):
#                 y0, y1 = i * cell_h, (i + 1) * cell_h
#                 x0, x1 = j * cell_w, (j + 1) * cell_w
#                 cell = img_arr[y0:y1, x0:x1]
#                 cell_np = cp.asnumpy(cell) if USE_GPU else cell
#                 lbp = local_binary_pattern(cell_np, 8 * radius, radius, method='uniform')
#                 hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 8 * radius + 3), range=(0, 8 * radius + 2))
#                 hist = hist.astype('float') / (hist.sum() + 1e-6)
#                 features.append(hist)

#         return np.concatenate(features)
#     except Exception as e:
#         logging.error(f"extract_lbp_features error: {e}")
#         return np.zeros(8 * radius + 2)
import os
import cv2
import numpy as np
import mediapipe as mp
import logging
from skimage.feature import local_binary_pattern

# -------------------------------
# Optional GPU acceleration
# -------------------------------
USE_GPU = False
try:
    import cupy as cp
    USE_GPU = True
    print("[INFO] ✓ CuPy GPU arrays enabled for processing")
except ImportError:
    import numpy as cp
    USE_GPU = False
    print("[INFO] CuPy not available, using CPU numpy arrays")

# -------------------------------
# Setup logging
# -------------------------------
logging.basicConfig(level=logging.INFO)
# SKIPPED_DIR = "texture_analysis/skipped"
SKIPPED_DIR = "sgd_texture_analysis_combined_5_90/skipped"
os.makedirs(SKIPPED_DIR, exist_ok=True)

# Mediapipe models
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh

# -------------------------------------------------------
# Helpers
# -------------------------------------------------------
def _clahe(gray: np.ndarray) -> np.ndarray:
    """Improve contrast for dark/flat images."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)

def _mp_try(image_rgb: np.ndarray, model_selection: int, min_conf: float):
    """Try MediaPipe face detection and return the best detection or None."""
    with mp_face_detection.FaceDetection(model_selection=model_selection,
                                         min_detection_confidence=min_conf) as fd:
        res = fd.process(image_rgb)
        if not res or not res.detections:
            return None
        return max(res.detections, key=lambda d: d.score[0] if d.score else 0.0)

# -------------------------------------------------------
# Screen / replay cues on aligned crop
# -------------------------------------------------------
def _screen_cues_for_aligned(aligned_224_uint8: np.ndarray) -> np.ndarray:
    g = aligned_224_uint8.astype(np.float32) / 255.0
    h, w = g.shape

    F = np.fft.fft2(g)
    S = np.fft.fftshift(np.abs(F))
    S /= (S.sum() + 1e-8)

    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h // 2, w // 2
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / max(cy, cx)
    hf_ratio = float(S[r > 0.35].sum())

    edges = cv2.Canny(aligned_224_uint8, 60, 180)
    edge_ratio = float((edges > 0).mean())

    bright_ratio = float((g > 0.95).mean())

    horiz_peak = float(S[cy, w // 4 : 3 * w // 4].max())
    vert_peak  = float(S[h // 4 : 3 * h // 4, cx].max())

    m = 0.05
    top = g[: int(h * m), :]
    bot = g[int(h * (1 - m)) :, :]
    left = g[:, : int(w * m)]
    right = g[:, int(w * (1 - m)) :]
    border = np.concatenate([top.ravel(), bot.ravel(), left.ravel(), right.ravel()])
    black_border_ratio = float((border < 0.08).mean())

    return np.array(
        [hf_ratio, edge_ratio, bright_ratio, horiz_peak, vert_peak, black_border_ratio],
        dtype=np.float32,
    )

# -------------------------------------------------------
# Robust Face Detection and Alignment (multi-attempt + fallback)
# -------------------------------------------------------
def detect_face_and_align(
    image: np.ndarray,
    filename: str,
    label: str,
    output_dirs,
    target_size: int = 224,
    context_scale: float = 1.5,   # keep more context (bezels/hands/glare)
    min_det_conf: float = 0.5,    # used in the first attempt
):
    """
    Returns:
        aligned (uint8, target_size x target_size),
        aux_features (list[float]) -> [cx, cy, rel_w, rel_h, area_frac, *screen_cues]
    """
    bbox_dir, crop_dir, landmark_dir = output_dirs
    os.makedirs(os.path.join(bbox_dir, label), exist_ok=True)
    os.makedirs(os.path.join(crop_dir, label), exist_ok=True)
    os.makedirs(os.path.join(landmark_dir, label), exist_ok=True)

    try:
        # Ensure GRAY and RGB versions
        if image.ndim == 2:
            gray = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image_rgb    = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        image_rgb_eq = cv2.cvtColor(_clahe(gray), cv2.COLOR_GRAY2RGB)

        # ---- Multi-attempt MediaPipe, then Haar fallback ----
        h, w = gray.shape[:2]
        det_bbox = None
        used_tag = None

        attempts = [
            ("mp_m1_c%.2f" % min_det_conf, image_rgb,    1, float(min_det_conf)),
            ("mp_m0_c0.50",                image_rgb,    0, 0.50),
            ("mp_m1_c0.40",                image_rgb_eq, 1, 0.40),
            ("mp_m0_c0.30",                image_rgb_eq, 0, 0.30),
        ]

        for tag, rgb, msel, conf in attempts:
            det = _mp_try(rgb, msel, conf)
            if det is None:
                continue
            bboxC = det.location_data.relative_bounding_box
            x, y, bw, bh = bboxC.xmin, bboxC.ymin, bboxC.width, bboxC.height
            if bw <= 0 or bh <= 0:
                continue
            x1 = int(max(0, round(x * w)))
            y1 = int(max(0, round(y * h)))
            x2 = int(min(w, round((x + bw) * w)))
            y2 = int(min(h, round((y + bh) * h)))
            if x2 <= x1 or y2 <= y1:
                continue
            det_bbox = (x1, y1, x2, y2)
            used_tag = tag
            break

        if det_bbox is None:
            gray_eq = _clahe(gray)
            face_cascade = cv2.CascadeClassifier(
                os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            )
            faces = face_cascade.detectMultiScale(
                gray_eq, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40)
            )
            if len(faces) > 0:
                x, y, ww, hh = max(faces, key=lambda f: f[2] * f[3])
                det_bbox = (x, y, x + ww, y + hh)
                used_tag = "haar"
            else:
                raise ValueError("No face detected")

        # ---- Expand bbox for context and crop ----
        x1, y1, x2, y2 = det_bbox
        cx_abs = (x1 + x2) / 2.0
        cy_abs = (y1 + y2) / 2.0
        half_w = (x2 - x1) * context_scale / 2.0
        half_h = (y2 - y1) * context_scale / 2.0

        x1 = int(max(0, cx_abs - half_w))
        y1 = int(max(0, cy_abs - half_h))
        x2 = int(min(w, cx_abs + half_w))
        y2 = int(min(h, cy_abs + half_h))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid expanded crop")

        crop = gray[y1:y2, x1:x2]
        aligned = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)

        # Save artifacts (record which detector succeeded)
        with open(os.path.join(bbox_dir, label, os.path.splitext(filename)[0] + ".txt"), "w") as f:
            f.write(f"{x1},{y1},{x2},{y2},{used_tag}")
        cv2.imwrite(os.path.join(crop_dir, label, filename), aligned)
        with open(os.path.join(landmark_dir, label, os.path.splitext(filename)[0] + ".txt"), "w") as f:
            f.write("")

        # Geometry + screen cues
        rel_w = (x2 - x1) / max(1.0, w)
        rel_h = (y2 - y1) / max(1.0, h)
        area_frac = rel_w * rel_h
        cx_n = (x1 + x2) / (2.0 * max(1.0, w))
        cy_n = (y1 + y2) / (2.0 * max(1.0, h))
        screen_cues = _screen_cues_for_aligned(aligned)

        aux_features = [cx_n, cy_n, rel_w, rel_h, area_frac]
        aux_features = np.concatenate([np.array(aux_features, dtype=np.float32), screen_cues]).tolist()

        return aligned, aux_features

    except Exception as e:
        skipped_path = os.path.join(SKIPPED_DIR, f"{label}_{filename}")
        try:
            cv2.imwrite(skipped_path, image)
        except Exception:
            pass
        logging.error(f"[SKIP] {filename}: {str(e)}")
        return None, None

# -------------------------------------------------------
# Optimized LBP Feature Extraction
# -------------------------------------------------------
def extract_lbp_features(image: np.ndarray, radius: int = 3, grid_size=(7, 7)) -> np.ndarray:
    """
    Compute uniform LBP histograms over a grid and concatenate.
    Returns a 1-D float32 vector of length grid_size[0]*grid_size[1]*(8*radius+2).
    """
    try:
        h, w = image.shape
        cell_h, cell_w = max(1, h // grid_size[0]), max(1, w // grid_size[1])
        features = []

        img_arr = cp.asarray(image) if USE_GPU else image

        for i in range(grid_size[0]):
            for j in range(grid_size[1]):
                y0, y1 = i * cell_h, (i + 1) * cell_h
                x0, x1 = j * cell_w, (j + 1) * cell_w
                cell = img_arr[y0:y1, x0:x1]
                cell_np = cp.asnumpy(cell) if USE_GPU else cell
                lbp = local_binary_pattern(cell_np, 8 * radius, radius, method="uniform")
                hist, _ = np.histogram(
                    lbp.ravel(),
                    bins=np.arange(0, 8 * radius + 3),
                    range=(0, 8 * radius + 2),
                )
                hist = hist.astype("float32") / (hist.sum() + 1e-6)
                features.append(hist.astype("float32"))

        return np.concatenate(features).astype("float32")

    except Exception as e:
        logging.error(f"extract_lbp_features error: {e}")
        n_bins = 8 * radius + 2
        n_cells = grid_size[0] * grid_size[1]
        return np.zeros(n_cells * n_bins, dtype="float32")
