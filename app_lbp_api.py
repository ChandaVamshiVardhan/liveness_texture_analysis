# import os
# import cv2
# import joblib
# import numpy as np
# import cudf
# import io

# from fastapi import FastAPI, File, UploadFile, HTTPException
# from fastapi.responses import JSONResponse, StreamingResponse
# from lbp_effic_module_b import detect_face_and_align, extract_lbp_features

# app = FastAPI()

# MODEL_PATH = "lbp_svm_models/lbp_model_fold_0.pkl"
# model = joblib.load(MODEL_PATH)
# IS_GPU = "cuml" in str(type(model)).lower()

# def read_imagefile(file) -> np.ndarray:
#     file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
#     image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
#     if image is None:
#         raise HTTPException(status_code=400, detail="Invalid image input.")
#     return image

# def run_prediction(image: np.ndarray, require_align: bool):
#     if require_align:
#         aligned, aux = detect_face_and_align(image, "temp.jpg", "real", ("", "", ""), target_size=224)
#         if aligned is None:
#             raise HTTPException(status_code=400, detail="Face alignment failed.")
#     else:
#         aligned = image
#         aux = [0.5, 0.5]

#     lbp = extract_lbp_features(aligned)
#     combined = np.concatenate([lbp, aux])
#     X = np.expand_dims(combined.astype(np.float32), axis=0)

#     if IS_GPU:
#         X_gpu = cudf.DataFrame(X)
#         preds = model.predict(X_gpu).to_numpy()
#         scores = model.decision_function(X_gpu).to_numpy()
#     else:
#         preds = model.predict(X)
#         scores = model.decision_function(X)

#     return {"label": "REAL" if preds[0] == 1 else "FAKE", "score": float(scores[0])}

# @app.post("/predict")
# async def predict(image: UploadFile = File(...)):
#     img = read_imagefile(image.file)
#     return JSONResponse(run_prediction(img, require_align=False))

# @app.post("/align_predict")
# async def align_predict(image: UploadFile = File(...)):
#     img = read_imagefile(image.file)
#     return JSONResponse(run_prediction(img, require_align=True))

# @app.post("/auto_predict")
# async def auto_predict(image: UploadFile = File(...)):
#     img = read_imagefile(image.file)
#     align_needed = img.shape != (224, 224)
#     return JSONResponse(run_prediction(img, require_align=align_needed))

# @app.post("/align")
# async def align(image: UploadFile = File(...)):
#     img = read_imagefile(image.file)
#     aligned, _ = detect_face_and_align(img, "temp.jpg", "real", ("", "", ""), target_size=224)
#     if aligned is None:
#         raise HTTPException(status_code=400, detail="Face alignment failed.")

#     _, buffer = cv2.imencode(".jpg", aligned)
#     return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/jpeg")


import os
import cv2
import joblib
import numpy as np
import cudf
import io

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from lbp_effic_module_b import detect_face_and_align, extract_lbp_features

app = FastAPI()

# -------------------------------
# Model loading
# -------------------------------
MODEL_PATH = "lbp_svm_models/lbp_model_fold_0_1.pkl"
model = joblib.load(MODEL_PATH)
IS_GPU = "cuml" in str(type(model)).lower()

# -------------------------------
# Thresholds & normalization knobs (env-overridable)
# -------------------------------
RAW_THR_DEFAULT = float(os.getenv("RAW_THR", "0.0"))          # raw decision_function cutoff
NORM_THR_DEFAULT = float(os.getenv("NORM_THR", "0.5"))        # normalized cutoff in [0,1]
SIGMOID_TEMP_DEFAULT = float(os.getenv("SIGMOID_TEMP", "1.0"))  # >1 softer, <1 sharper

# -------------------------------
# Utils
# -------------------------------
def read_imagefile(file) -> np.ndarray:
    file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image input.")
    return image

def normalize_score(raw: float, temp: float) -> float:
    """Map raw SVM score to [0,1] using a temperature-controlled sigmoid."""
    t = max(float(temp), 1e-6)
    return float(1.0 / (1.0 + np.exp(-raw / t)))

def format_lbp_output(norm_score: float, norm_thr: float, label: str):
    pretty = "Real" if str(label).upper() == "REAL" else "Fake"
    return {
        "LBP ": {
            "Prediction": pretty,          # from model.predict()
            "Threshold": f"{norm_thr}",    # normalized threshold as string
            "Score": float(norm_score)     # normalized score (0..1)
        }
    }


# -------------------------------
# Core prediction
# -------------------------------
def run_prediction(
    image: np.ndarray,
    require_align: bool,
    raw_thr: float,
    norm_thr: float,
    temp: float,
):
    # Align (optional)
    if require_align:
        aligned, aux = detect_face_and_align(image, "temp.jpg", "real", ("", "", ""), target_size=224)
        if aligned is None:
            raise HTTPException(status_code=400, detail="Face alignment failed.")
    else:
        aligned = image
        aux = [0.5, 0.5]  # fallback aux features

    # Features
    lbp = extract_lbp_features(aligned)
    combined = np.concatenate([lbp, aux])
    X = np.expand_dims(combined.astype(np.float32), axis=0)

    # Model inference
    if IS_GPU:
      if np.isnan(X).any():
        print("WARNING: NaNs found in feature vector. Replacing with 0.0.")
        X = np.nan_to_num(X, nan=0.0)  # Safe replacement
      X_gpu = cudf.DataFrame(X)
      preds = model.predict(X_gpu).to_numpy()
      scores = model.decision_function(X_gpu).to_numpy()

    else:
        preds = model.predict(X)
        scores = model.decision_function(X)

    raw = float(scores[0])
    norm = normalize_score(raw, temp)

    # Keep model's predicted label unchanged
    model_label = "REAL" if preds[0] == 1 else "FAKE"

    # Check thresholds (for visibility/tuning)
    passes_raw_thr = raw >= raw_thr
    passes_norm_thr = norm >= norm_thr

    return {
        "label": model_label,                  # from model.predict()
        "raw_score": raw,                      # unbounded; >0 tends to REAL
        "normalized_score": norm,              # 0..1
        "thresholds": {
            "raw": float(raw_thr),
            "normalized": float(norm_thr),
            "temp": float(temp),
        },
        "threshold_decisions": {
            "meets_raw_threshold": bool(passes_raw_thr),
            "meets_normalized_threshold": bool(passes_norm_thr),
        },
    }

# -------------------------------
# Endpoints
# -------------------------------
# @app.post("/predict")
# async def predict(
#     image: UploadFile = File(...),
#     raw_thr: float = RAW_THR_DEFAULT,
#     norm_thr: float = NORM_THR_DEFAULT,
#     temp: float = SIGMOID_TEMP_DEFAULT,
# ):
#     img = read_imagefile(image.file)
#     return JSONResponse(
#         run_prediction(
#             img,
#             require_align=False,
#             raw_thr=raw_thr,
#             norm_thr=norm_thr,
#             temp=temp,
#         )
#     )

# @app.post("/align_predict")
# async def align_predict(
#     image: UploadFile = File(...),
#     raw_thr: float = RAW_THR_DEFAULT,
#     norm_thr: float = NORM_THR_DEFAULT,
#     temp: float = SIGMOID_TEMP_DEFAULT,
# ):
#     img = read_imagefile(image.file)
#     return JSONResponse(
#         run_prediction(
#             img,
#             require_align=True,
#             raw_thr=raw_thr,
#             norm_thr=norm_thr,
#             temp=temp,
#         )
#     )
@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    raw_thr: float = RAW_THR_DEFAULT,
    norm_thr: float = NORM_THR_DEFAULT,
    temp: float = SIGMOID_TEMP_DEFAULT,
):
    img = read_imagefile(image.file)
    res = run_prediction(
        img,
        require_align=False,
        raw_thr=raw_thr,
        norm_thr=norm_thr,
        temp=temp,
    )
    combined = format_lbp_output(res["normalized_score"], norm_thr, res["label"])
    combined["Raw"] = res   # keep the old format here
    return JSONResponse(combined)


@app.post("/align_predict")
async def align_predict(
    image: UploadFile = File(...),
    raw_thr: float = RAW_THR_DEFAULT,
    norm_thr: float = NORM_THR_DEFAULT,
    temp: float = SIGMOID_TEMP_DEFAULT,
):
    img = read_imagefile(image.file)
    res = run_prediction(
        img,
        require_align=True,
        raw_thr=raw_thr,
        norm_thr=norm_thr,
        temp=temp,
    )
    combined = format_lbp_output(res["normalized_score"], norm_thr, res["label"])
    combined["Raw"] = res   # keep the old format here
    return JSONResponse(combined)

@app.post("/auto_predict")
async def auto_predict(
    image: UploadFile = File(...),
    raw_thr: float = RAW_THR_DEFAULT,
    norm_thr: float = NORM_THR_DEFAULT,
    temp: float = SIGMOID_TEMP_DEFAULT,
):
    img = read_imagefile(image.file)
    align_needed = img.shape != (224, 224)
    return JSONResponse(
        run_prediction(
            img,
            require_align=align_needed,
            raw_thr=raw_thr,
            norm_thr=norm_thr,
            temp=temp,
        )
    )

@app.post("/align")
async def align(image: UploadFile = File(...)):
    img = read_imagefile(image.file)
    aligned, _ = detect_face_and_align(img, "temp.jpg", "real", ("", "", ""), target_size=224)
    if aligned is None:
        raise HTTPException(status_code=400, detail="Face alignment failed.")

    _, buffer = cv2.imencode(".jpg", aligned)
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/jpeg")
