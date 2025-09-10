# # app.py
# import os
# import io
# import cv2
# import joblib
# import numpy as np
# from typing import List, Dict, Any

# from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Request, Header
# from fastapi.responses import JSONResponse, StreamingResponse
# from contextlib import asynccontextmanager

# from lbp_effic_module_b import detect_face_and_align, extract_lbp_features

# # -------------------------------
# # Optional GPU deps
# # -------------------------------
# try:
#     import cudf  # noqa: F401
#     HAS_CUDF = True
# except Exception:
#     HAS_CUDF = False

# # -------------------------------
# # Config (env-overridable)
# # -------------------------------
# MODELS_DIR = os.getenv("MODELS_DIR", "lbp_svm_models").strip()
# TARGET_SIZE_DEFAULT = int(os.getenv("TARGET_SIZE", "224"))

# RAW_THR_DEFAULT = float(os.getenv("RAW_THR", "0.0"))            # cutoff for avg_raw_score
# NORM_THR_DEFAULT = float(os.getenv("NORM_THR", "0.5"))          # cutoff for combined_normalized_score
# SIGMOID_TEMP_DEFAULT = float(os.getenv("SIGMOID_TEMP", "1.0"))  # >1 softer, <1 sharper

# # Optional admin token for hot reload endpoint
# ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "").strip()

# # -------------------------------
# # Helpers
# # -------------------------------
# def sigmoid(x: float, temp: float) -> float:
#     t = max(float(temp), 1e-6)
#     return float(1.0 / (1.0 + np.exp(-x / t)))

# def read_imagefile(file) -> np.ndarray:
#     file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
#     image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
#     if image is None:
#         raise HTTPException(status_code=400, detail="Invalid image input.")
#     return image

# def format_lbp_output(norm_score: float, norm_thr: float, label: str):
#     pretty = "Real" if str(label).upper() == "REAL" else "Fake"
#     return {
#         "LBP ": {
#             "Prediction": pretty,
#             "Threshold": f"{norm_thr}",
#             "Score": float(norm_score)
#         }
#     }

# def decision_margin_for_class1(model, raw_score: float) -> float:
#     """Align margin so that positive means class=1 (REAL)."""
#     try:
#         classes = getattr(model, "classes_", None)
#         if classes is not None and len(classes) == 2:
#             return raw_score if classes[1] == 1 else -raw_score
#     except Exception:
#         pass
#     return raw_score

# def load_models_from_dir(models_dir: str) -> List[Dict[str, Any]]:
#     if not models_dir or not os.path.isdir(models_dir):
#         raise RuntimeError(f"Models dir not found: {models_dir}")

#     pkl_paths = [
#         os.path.join(models_dir, f)
#         for f in sorted(os.listdir(models_dir))
#         if f.lower().endswith(".pkl")
#     ]
#     if not pkl_paths:
#         raise RuntimeError(f"No .pkl models found in {models_dir}")

#     models: List[Dict[str, Any]] = []
#     for p in pkl_paths:
#         m = joblib.load(p)
#         m_type = str(type(m)).lower()
#         is_gpu = ("cuml" in m_type) or ("rapids" in m_type)
#         if is_gpu and not HAS_CUDF:
#             print(f"[WARN] Skipping GPU model (cuDF missing): {p}")
#             continue
#         models.append({"path": p, "model": m, "gpu": is_gpu})

#     if not models:
#         raise RuntimeError("No usable models loaded (only GPU models found but cuDF missing).")

#     print(f"[INFO] Loaded {len(models)} models:")
#     for i, md in enumerate(models):
#         print(f"  [{i}] {'GPU' if md['gpu'] else 'CPU'} -> {md['path']}")
#     print("[INFO] cuDF available:", HAS_CUDF)
#     return models

# def model_predict_margin(mdict: Dict[str, Any], feature_vec: np.ndarray):
#     """
#     Returns raw margin aligned to class=1 (REAL) or None if not available.
#     """
#     m = mdict["model"]
#     is_gpu = mdict["gpu"]

#     # Prepare X
#     if is_gpu:
#         import cudf  # local import safe here
#         X = cudf.DataFrame([feature_vec.astype(np.float32)])
#     else:
#         X = feature_vec.reshape(1, -1)

#     # decision_function
#     try:
#         df = m.decision_function(X)
#         if is_gpu:
#             df = df.to_numpy()
#         raw = float(df[0])
#         return decision_margin_for_class1(m, raw)
#     except Exception:
#         # Compute from coef_/intercept_ (sklearn only)
#         try:
#             if not is_gpu:
#                 coef_ = getattr(m, "coef_", None)
#                 intercept_ = getattr(m, "intercept_", None)
#                 if coef_ is not None and intercept_ is not None:
#                     raw = float(np.dot(feature_vec, coef_.ravel()) + intercept_.ravel()[0])
#                     return decision_margin_for_class1(m, raw)
#         except Exception:
#             pass
#     return None

# def ensemble_scores(
#     image: np.ndarray,
#     models: List[Dict[str, Any]],
#     require_align: bool,
#     raw_thr: float,
#     norm_thr: float,
#     temp: float,
#     target_size: int = TARGET_SIZE_DEFAULT,
#     return_per_model: bool = False,
# ):
#     # Align (optional)
#     if require_align:
#         aligned, aux = detect_face_and_align(image, "temp.jpg", "real", ("", "", ""), target_size=target_size)
#         if aligned is None:
#             raise HTTPException(status_code=400, detail="Face alignment failed.")
#     else:
#         aligned = image
#         aux = [0.5, 0.5]  # fallback aux features

#     # Features
#     lbp = extract_lbp_features(aligned)
#     combined = np.concatenate([lbp, aux]).astype(np.float32)

#     # Per-model margins (aligned to class=1)
#     per_model_debug = [] 
#     margins = []
#     # for md in models:
#     #     margin = model_predict_margin(md, combined)
#     #     if margin is not None:
#     #         margins.append(margin)
#     for i, md in enumerate(models):
#         margin = model_predict_margin(md, combined)
#         if margin is not None:
#             margins.append(margin)
#             if return_per_model:           # <-- NEW
#                 per_model_debug.append({
#                     "index": i,
#                     "model": os.path.basename(md["path"]),
#                     "raw_margin": float(margin),
#                     "normalized": float(1.0 / (1.0 + np.exp(-margin / max(temp, 1e-6))))
#                 })

#     if len(margins) == 0:
#         raise HTTPException(status_code=500, detail="No usable margins from any model.")

#     margins = np.array(margins, dtype=np.float32)

#     # 1) Average raw margin (this is your raw_score)
#     avg_raw = float(np.mean(margins))

#     # 2) Average normalized score (mean of per-model sigmoid)
#     per_model_norms = 1.0 / (1.0 + np.exp(-margins / max(temp, 1e-6)))
#     avg_norm = float(np.mean(per_model_norms))

#     # 3) Combined normalized = sigmoid(avg_raw/temp)
#     combined_norm = sigmoid(avg_raw, temp)

#     # Final label by combined normalized threshold (stable default)
#     label = "REAL" if combined_norm >= norm_thr else "FAKE"

#     result = {
#         "label": label,
#         "raw_score": avg_raw,                       # mean of ALL model margins
#         "normalized_score": combined_norm,          # main normalized score (combined)
#         "avg_raw_score": avg_raw,                   # same as raw_score (kept for clarity)
#         "avg_normalized_score": avg_norm,           # mean of per-model normalized scores
#         "combined_normalized_score": combined_norm, # sigmoid(avg_raw/temp)
#         "models_used": int(len(margins)),
#         "thresholds": {
#             "raw": float(raw_thr),
#             "normalized": float(norm_thr),
#             "temp": float(temp),
#         },
#         "threshold_decisions": {
#             "meets_raw_threshold": bool(avg_raw >= raw_thr),
#             "meets_normalized_threshold": bool(combined_norm >= norm_thr),
#         },
#     }
#     if return_per_model:                   # <-- NEW
#         result["per_model_scores"] = per_model_debug
#     return result    
    

# # -------------------------------
# # FastAPI lifespan: preload once
# # -------------------------------
# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     # Startup
#     app.state.models = load_models_from_dir(MODELS_DIR)
#     yield
#     # Shutdown (nothing special)

# app = FastAPI(lifespan=lifespan)

# # Dependency to access preloaded models
# def get_models(request: Request) -> List[Dict[str, Any]]:
#     models = getattr(request.app.state, "models", None)
#     if not models:
#         raise HTTPException(status_code=500, detail="Models are not loaded.")
#     return models

# # -------------------------------
# # Endpoints
# # -------------------------------
# @app.post("/predict")
# async def predict(
#     image: UploadFile = File(...),
#     raw_thr: float = RAW_THR_DEFAULT,
#     norm_thr: float = NORM_THR_DEFAULT,
#     temp: float = SIGMOID_TEMP_DEFAULT,
#     target_size: int = TARGET_SIZE_DEFAULT,
#     models: List[Dict[str, Any]] = Depends(get_models),
# ):
#     img = read_imagefile(image.file)
#     res = ensemble_scores(img, models, False, raw_thr, norm_thr, temp, target_size)
#     combined = format_lbp_output(res["normalized_score"], norm_thr, res["label"])
#     combined["Raw"] = res
#     return JSONResponse(combined)

# @app.post("/align_predict")
# async def align_predict(
#     image: UploadFile = File(...),
#     raw_thr: float = RAW_THR_DEFAULT,
#     norm_thr: float = NORM_THR_DEFAULT,
#     temp: float = SIGMOID_TEMP_DEFAULT,
#     target_size: int = TARGET_SIZE_DEFAULT,
#     debug: bool = False, 
#     models: List[Dict[str, Any]] = Depends(get_models),
# ):
#     img = read_imagefile(image.file)
#     # res = ensemble_scores(img, models, True, raw_thr, norm_thr, temp, target_size)
#     # combined = format_lbp_output(res["normalized_score"], norm_thr, res["label"])
#     # combined["Raw"] = res
#     # return JSONResponse(combined)
#     res = ensemble_scores(
#         img, models,
#         require_align=True,
#         raw_thr=raw_thr,
#         norm_thr=norm_thr,
#         temp=temp,
#         target_size=target_size,
#         return_per_model=debug,                           # <-- NEW
#     )

#     # keep your existing structure
#     raw_payload = dict(res)
#     per_model = raw_payload.pop("per_model_scores", None) # strip out from Raw

#     combined = format_lbp_output(res["normalized_score"], norm_thr, res["label"])
#     combined["Raw"] = raw_payload

#     if debug and per_model is not None:                   # <-- NEW
#         combined["Debug"] = {
#             "per_model_scores": per_model,
#             "models_total_loaded": len(models)
#         }

#     return JSONResponse(combined)

# @app.post("/auto_predict")
# async def auto_predict(
#     image: UploadFile = File(...),
#     raw_thr: float = RAW_THR_DEFAULT,
#     norm_thr: float = NORM_THR_DEFAULT,
#     temp: float = SIGMOID_TEMP_DEFAULT,
#     target_size: int = TARGET_SIZE_DEFAULT,
#     models: List[Dict[str, Any]] = Depends(get_models),
# ):
#     img = read_imagefile(image.file)
#     align_needed = img.shape != (target_size, target_size)
#     return JSONResponse(
#         ensemble_scores(img, models, align_needed, raw_thr, norm_thr, temp, target_size)
#     )

# @app.post("/align")
# async def align(image: UploadFile = File(...), target_size: int = TARGET_SIZE_DEFAULT):
#     img = read_imagefile(image.file)
#     aligned, _ = detect_face_and_align(img, "temp.jpg", "real", ("", "", ""), target_size=target_size)
#     if aligned is None:
#         raise HTTPException(status_code=400, detail="Face alignment failed.")
#     _, buffer = cv2.imencode(".jpg", aligned)
#     return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/jpeg")

# # Optional: hot-reload models without restart
# @app.post("/admin/reload_models")
# async def reload_models(request: Request, x_admin_token: str | None = Header(default=None)):
#     if ADMIN_TOKEN:
#         if not x_admin_token or x_admin_token != ADMIN_TOKEN:
#             raise HTTPException(status_code=401, detail="Unauthorized")
#     try:
#         request.app.state.models = load_models_from_dir(MODELS_DIR)
#         return {"status": "ok", "loaded": len(request.app.state.models)}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Reload failed: {e}")
# app.py
import os
import io
import cv2
import joblib
import numpy as np
from typing import List, Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Request, Header
from fastapi.responses import JSONResponse, StreamingResponse
from contextlib import asynccontextmanager

from lbp_effic_module_b import detect_face_and_align, extract_lbp_features

# -------------------------------
# Optional GPU deps
# -------------------------------
try:
    import cudf  # noqa: F401
    HAS_CUDF = True
except Exception:
    HAS_CUDF = False

# -------------------------------
# Config (env-overridable)
# -------------------------------
MODELS_DIR = os.getenv("MODELS_DIR", "lbp_svm_models").strip()
TARGET_SIZE_DEFAULT = int(os.getenv("TARGET_SIZE", "224"))

RAW_THR_DEFAULT = float(os.getenv("RAW_THR", "0.0"))            # cutoff for avg_raw_score
NORM_THR_DEFAULT = float(os.getenv("NORM_THR", "0.5"))          # cutoff for combined_normalized_score
SIGMOID_TEMP_DEFAULT = float(os.getenv("SIGMOID_TEMP", "1.0"))  # >1 softer, <1 sharper

# Optional admin token for hot reload endpoint
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "").strip()
PRINT_CLASSES = os.getenv("PRINT_CLASSES", "0") == "1"

# -------------------------------
# Helpers
# -------------------------------
def sigmoid(x: float, temp: float) -> float:
    t = max(float(temp), 1e-6)
    return float(1.0 / (1.0 + np.exp(-x / t)))

def read_imagefile(file) -> np.ndarray:
    file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image input.")
    return image

def format_lbp_output(norm_score: float, norm_thr: float, label: str):
    pretty = "Real" if str(label).upper() == "REAL" else "Fake"
    return {
        "LBP ": {
            "Prediction": pretty,
            "Threshold": f"{norm_thr}",
            "Score": float(norm_score)
        }
    }

def _normalize_classes_array(classes):
    """Convert sklearn/cuML classes_ to a plain python list of scalars/strings."""
    if classes is None:
        return None
    try:
        if hasattr(classes, "to_numpy"):  # cuDF Series -> numpy
            classes = classes.to_numpy()
    except Exception:
        pass
    try:
        classes = list(classes)
    except Exception:
        return None
    norm = []
    for c in classes:
        try:
            if hasattr(c, "item"):  # numpy scalar
                c = c.item()
        except Exception:
            pass
        norm.append(c)
    return norm

def decision_margin_for_class1(model, raw_score: float) -> float:
    """
    Force 'positive margin' to mean REAL, regardless of how classes_ is ordered/typed.
    In sklearn/cuML, positive margin points to classes_[1].
    Flip iff REAL is stored at index 0.
    """
    classes = _normalize_classes_array(getattr(model, "classes_", None))
    if not classes or len(classes) != 2:
        return raw_score

    # Find which index is REAL (string-insensitive or integer 1).
    real_idx = None
    for idx, val in enumerate(classes):
        if isinstance(val, str) and val.strip().lower() == "real":
            real_idx = idx
            break
    if real_idx is None and 1 in classes:
        real_idx = classes.index(1)
    if real_idx is None:
        # Fallback assumption: REAL is the second class
        real_idx = 1

    # Positive margin points to classes_[1]; flip if REAL is at index 0
    return raw_score if real_idx == 1 else -raw_score

def load_models_from_dir(models_dir: str) -> List[Dict[str, Any]]:
    if not models_dir or not os.path.isdir(models_dir):
        raise RuntimeError(f"Models dir not found: {models_dir}")

    pkl_paths = [
        os.path.join(models_dir, f)
        for f in sorted(os.listdir(models_dir))
        if f.lower().endswith(".pkl")
    ]
    if not pkl_paths:
        raise RuntimeError(f"No .pkl models found in {models_dir}")

    models: List[Dict[str, Any]] = []
    for p in pkl_paths:
        m = joblib.load(p)
        m_type = str(type(m)).lower()
        is_gpu = ("cuml" in m_type) or ("rapids" in m_type)
        if is_gpu and not HAS_CUDF:
            print(f"[WARN] Skipping GPU model (cuDF missing): {p}")
            continue
        models.append({"path": p, "model": m, "gpu": is_gpu})

        if PRINT_CLASSES:
            cls = _normalize_classes_array(getattr(m, "classes_", None))
            print(f"[INFO] classes_ for {os.path.basename(p)} -> {cls}")

    if not models:
        raise RuntimeError("No usable models loaded (only GPU models found but cuDF missing).")

    print(f"[INFO] Loaded {len(models)} models:")
    for i, md in enumerate(models):
        print(f"  [{i}] {'GPU' if md['gpu'] else 'CPU'} -> {md['path']}")
    print("[INFO] cuDF available:", HAS_CUDF)
    return models

def model_predict_margin(mdict: Dict[str, Any], feature_vec: np.ndarray):
    """
    Returns (raw_native, raw_aligned) margins.
    raw_native  : direct decision_function output (model's own sign)
    raw_aligned : sign-aligned so positive => REAL (via decision_margin_for_class1)
    """
    m = mdict["model"]
    is_gpu = mdict["gpu"]

    # Prepare X
    if is_gpu:
        import cudf  # local import safe here
        X = cudf.DataFrame([feature_vec.astype(np.float32)])
    else:
        X = feature_vec.reshape(1, -1)

    # decision_function
    try:
        df = m.decision_function(X)
        if is_gpu:
            df = df.to_numpy()
        raw_native = float(df[0])
        raw_aligned = decision_margin_for_class1(m, raw_native)
        return raw_native, raw_aligned
    except Exception:
        # Compute from coef_/intercept_ (sklearn only)
        try:
            if not is_gpu:
                coef_ = getattr(m, "coef_", None)
                intercept_ = getattr(m, "intercept_", None)
                if coef_ is not None and intercept_ is not None:
                    raw_native = float(np.dot(feature_vec, coef_.ravel()) + intercept_.ravel()[0])
                    raw_aligned = decision_margin_for_class1(m, raw_native)
                    return raw_native, raw_aligned
        except Exception:
            pass
    return None, None

def ensemble_scores(
    image: np.ndarray,
    models: List[Dict[str, Any]],
    require_align: bool,
    raw_thr: float,
    norm_thr: float,
    temp: float,
    target_size: int = TARGET_SIZE_DEFAULT,
    return_per_model: bool = False,
):
    # Align (optional)
    if require_align:
        aligned, aux = detect_face_and_align(image, "temp.jpg", "real", ("", "", ""), target_size=target_size)
        if aligned is None:
            raise HTTPException(status_code=400, detail="Face alignment failed.")
    else:
        aligned = image
        aux = [0.5, 0.5]  # fallback aux features

    # Features
    lbp = extract_lbp_features(aligned)
    combined = np.concatenate([lbp, aux]).astype(np.float32)

    # Per-model margins (aligned to class=1)
    per_model_debug = []
    aligned_margins = []

    for i, md in enumerate(models):
        raw_native, raw_aligned = model_predict_margin(md, combined)
        if raw_aligned is not None:
            aligned_margins.append(raw_aligned)
            if return_per_model:
                per_model_debug.append({
                    "index": i,
                    "model": os.path.basename(md["path"]),
                    "raw_native": float(raw_native) if raw_native is not None else None,
                    "raw_margin": float(raw_aligned),
                    "normalized": float(1.0 / (1.0 + np.exp(-raw_aligned / max(temp, 1e-6))))
                })

    if len(aligned_margins) == 0:
        raise HTTPException(status_code=500, detail="No usable margins from any model.")

    margins = np.array(aligned_margins, dtype=np.float32)

    # 1) Average raw margin (this is your raw_score)
    avg_raw = float(np.mean(margins))

    # 2) Average normalized score (mean of per-model sigmoid)
    per_model_norms = 1.0 / (1.0 + np.exp(-margins / max(temp, 1e-6)))
    avg_norm = float(np.mean(per_model_norms))

    # 3) Combined normalized = sigmoid(avg_raw/temp)
    combined_norm = sigmoid(avg_raw, temp)

    # Final label by combined normalized threshold (stable default)
    label = "REAL" if combined_norm >= norm_thr else "FAKE"

    result = {
        "label": label,
        "raw_score": avg_raw,                       # mean of ALL aligned margins
        "normalized_score": combined_norm,          # main normalized score (combined)
        "avg_raw_score": avg_raw,                   # same as raw_score (kept for clarity)
        "avg_normalized_score": avg_norm,           # mean of per-model normalized scores
        "combined_normalized_score": combined_norm, # sigmoid(avg_raw/temp)
        "models_used": int(len(margins)),
        "thresholds": {
            "raw": float(raw_thr),
            "normalized": float(norm_thr),
            "temp": float(temp),
        },
        "threshold_decisions": {
            "meets_raw_threshold": bool(avg_raw >= raw_thr),
            "meets_normalized_threshold": bool(combined_norm >= norm_thr),
        },
    }
    if return_per_model:
        result["per_model_scores"] = per_model_debug
    return result

# -------------------------------
# FastAPI lifespan: preload once
# -------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    app.state.models = load_models_from_dir(MODELS_DIR)
    yield
    # Shutdown (nothing special)

app = FastAPI(lifespan=lifespan)

# Dependency to access preloaded models
def get_models(request: Request) -> List[Dict[str, Any]]:
    models = getattr(request.app.state, "models", None)
    if not models:
        raise HTTPException(status_code=500, detail="Models are not loaded.")
    return models

# -------------------------------
# Endpoints
# -------------------------------
@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    raw_thr: float = RAW_THR_DEFAULT,
    norm_thr: float = NORM_THR_DEFAULT,
    temp: float = SIGMOID_TEMP_DEFAULT,
    target_size: int = TARGET_SIZE_DEFAULT,
    models: List[Dict[str, Any]] = Depends(get_models),
):
    img = read_imagefile(image.file)
    res = ensemble_scores(img, models, False, raw_thr, norm_thr, temp, target_size)
    combined = format_lbp_output(res["normalized_score"], norm_thr, res["label"])
    combined["Raw"] = res
    return JSONResponse(combined)

@app.post("/align_predict")
async def align_predict(
    image: UploadFile = File(...),
    raw_thr: float = RAW_THR_DEFAULT,
    norm_thr: float = NORM_THR_DEFAULT,
    temp: float = SIGMOID_TEMP_DEFAULT,
    target_size: int = TARGET_SIZE_DEFAULT,
    debug: bool = False,
    models: List[Dict[str, Any]] = Depends(get_models),
):
    img = read_imagefile(image.file)
    res = ensemble_scores(
        img, models,
        require_align=True,
        raw_thr=raw_thr,
        norm_thr=norm_thr,
        temp=temp,
        target_size=target_size,
        return_per_model=debug,
    )

    # keep your existing structure
    raw_payload = dict(res)
    per_model = raw_payload.pop("per_model_scores", None)

    combined = format_lbp_output(res["normalized_score"], norm_thr, res["label"])
    combined["Raw"] = raw_payload

    if debug and per_model is not None:
        combined["Debug"] = {
            "per_model_scores": per_model,
            "models_total_loaded": len(models)
        }

    return JSONResponse(combined)

@app.post("/auto_predict")
async def auto_predict(
    image: UploadFile = File(...),
    raw_thr: float = RAW_THR_DEFAULT,
    norm_thr: float = NORM_THR_DEFAULT,
    temp: float = SIGMOID_TEMP_DEFAULT,
    target_size: int = TARGET_SIZE_DEFAULT,
    models: List[Dict[str, Any]] = Depends(get_models),
):
    img = read_imagefile(image.file)
    align_needed = img.shape != (target_size, target_size)
    return JSONResponse(
        ensemble_scores(img, models, align_needed, raw_thr, norm_thr, temp, target_size)
    )

@app.post("/align")
async def align(image: UploadFile = File(...), target_size: int = TARGET_SIZE_DEFAULT):
    img = read_imagefile(image.file)
    aligned, _ = detect_face_and_align(img, "temp.jpg", "real", ("", "", ""), target_size=target_size)
    if aligned is None:
        raise HTTPException(status_code=400, detail="Face alignment failed.")
    _, buffer = cv2.imencode(".jpg", aligned)
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/jpeg")

# Optional: hot-reload models without restart
@app.post("/admin/reload_models")
async def reload_models(request: Request, x_admin_token: str | None = Header(default=None)):
    if ADMIN_TOKEN:
        if not x_admin_token or x_admin_token != ADMIN_TOKEN:
            raise HTTPException(status_code=401, detail="Unauthorized")
    try:
        request.app.state.models = load_models_from_dir(MODELS_DIR)
        return {"status": "ok", "loaded": len(request.app.state.models)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reload failed: {e}")
