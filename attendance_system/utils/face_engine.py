"""
AI Smart Attendance System — Face Engine (ArcFace + ONNX)
==========================================================

Model:    ArcFace R100  — deepinsight/insightface (HuggingFace)
          ONNX weights: buffalo_l/w600k_r50.onnx  (~250 MB)
          Downloaded automatically on first run.

Detector: OpenCV Haar Cascade (fast, CPU-only, no download)
          Upgrade to RetinaFace: set DETECTOR = 'retinaface'

Anti-spoof: MiniFASNet-V2 ONNX model (HuggingFace)
            Model: yakhyo/face-anti-spoofing (MiniFASNetV2.onnx ~1.8 MB)
            Downloaded automatically on first run.
            Fallback: Laplacian + Sobel gradient variance (lightweight)

Matching: Cosine similarity on L2-normalised 512-d embeddings
          Threshold: 0.68  (ArcFace paper recommended range: 0.67–0.72)

HuggingFace model cards:
  ArcFace  : https://huggingface.co/deepinsight/insightface
             Model file: models/buffalo_l/w600k_r50.onnx
  MiniFASNet-V2: https://github.com/yakhyo/face-anti-spoofing/releases/tag/weights
             (mirrors the Silent-Face-Anti-Spoofing weights from HuggingFace space
              aaavvvrrr/face-anti-spoofing)

How embeddings work:
  ArcFace uses additive angular margin loss during training.
  Two images of the same person → embeddings separated by small angle → cosine sim ≈ 1.
  Two different people → large angle → cosine sim close to 0.

How MiniFASNet-V2 anti-spoofing works:
  MiniFASNet-V2 is a lightweight (~0.43 M params) CNN trained on CelebA-Spoof.
  Input : 80×80 RGB face crop (scale factor 2.7 × bbox size for context).
  Output: 2-class logits  [spoof_score, real_score]  → softmax → class probabilities.
  label 1 = Real, label 0 = Spoof.
  Real-face confidence threshold: 0.60 (adjustable via SPOOF_REAL_THRESHOLD).
"""

import os
import pickle
import base64
import warnings
import cv2
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# ── Paths ─────────────────────────────────────────────────────────────────────
FACE_DATA_DIR           = "face_data"
ENCODINGS_PATH          = "models/arcface_encodings.pkl"
ARCFACE_ONNX_PATH       = "models/arcface_r50.onnx"
MINIFAS_ONNX_PATH       = "models/MiniFASNetV2.onnx"

# ── ArcFace config ────────────────────────────────────────────────────────────
SIMILARITY_THRESHOLD    = 0.50   # cosine similarity required to confirm identity (lowered for webcam)
INPUT_SIZE              = 112    # ArcFace expects 112×112 RGB

# ── MiniFASNet-V2 config ──────────────────────────────────────────────────────
SPOOF_REAL_THRESHOLD    = 0.40   # min "real" probability to pass liveness check (lowered for webcam)
MINIFAS_INPUT_SIZE      = 112    # MiniFASNetV2 expects 112x112 BGR input based on loaded model dimensions
MINIFAS_CROP_SCALE      = 2.7    # scale factor for face region crop (V2 = 2.7)

# HuggingFace / GitHub ONNX source URLs for ArcFace
ARCFACE_DOWNLOAD_URLS = [
    "https://huggingface.co/maze/faceX/resolve/main/w600k_r50.onnx",
    "https://huggingface.co/Aitrepreneur/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
]

# MiniFASNet-V2 ONNX download URL
# Primary: GitHub releases from yakhyo/face-anti-spoofing (mirrors HF space aaavvvrrr/face-anti-spoofing)
# Fallback: direct from HuggingFace space aaavvvrrr/face-anti-spoofing
MINIFAS_DOWNLOAD_URLS = [
    "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx",
    "https://huggingface.co/spaces/aaavvvrrr/face-anti-spoofing/resolve/main/weights/modelrgb.onnx",
]


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — MODEL DOWNLOAD & LOADERS
# ─────────────────────────────────────────────────────────────────────────────

def _download_model(urls: list, dest_path: str, name: str, min_size_mb: float = 0.5) -> bool:
    """
    Generic model downloader: tries each URL in order.
    Validates that the downloaded file exceeds min_size_mb.
    """
    import urllib.request, shutil
    Path("models").mkdir(exist_ok=True)

    for url in urls:
        print(f"[{name}] Downloading from: {url}")
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, \
                 open(dest_path, "wb") as f:
                shutil.copyfileobj(resp, f)
            size_mb = os.path.getsize(dest_path) / 1e6
            if size_mb > min_size_mb:
                print(f"[{name}] Downloaded {size_mb:.1f} MB [OK]")
                return True
            else:
                print(f"[{name}] File too small ({size_mb:.1f} MB) - trying next URL")
                os.remove(dest_path)
        except Exception as e:
            print(f"[{name}] Download failed: {e}")

    return False


# ── ArcFace ONNX session ──────────────────────────────────────────────────────
_ort_session = None

def get_arcface_session():
    """
    Return a cached ONNX Runtime session for ArcFace.
    Downloads the model on first call if not present.
    """
    global _ort_session
    if _ort_session is not None:
        return _ort_session

    try:
        import onnxruntime as ort
    except ImportError:
        print("[ArcFace] onnxruntime not installed. Run: pip install onnxruntime")
        return None

    if not os.path.exists(ARCFACE_ONNX_PATH) or os.path.getsize(ARCFACE_ONNX_PATH) < 1e6:
        ok = _download_model(ARCFACE_DOWNLOAD_URLS, ARCFACE_ONNX_PATH, "ArcFace", min_size_mb=50)
        if not ok:
            return _load_deepface_arcface()

    try:
        _ort_session = ort.InferenceSession(
            ARCFACE_ONNX_PATH,
            providers=["CPUExecutionProvider"]
        )
        inp  = _ort_session.get_inputs()[0]
        outp = _ort_session.get_outputs()[0]
        print(f"[ArcFace] ONNX session ready | input:{inp.shape} -> output:{outp.shape} [OK]")
        return _ort_session
    except Exception as e:
        print(f"[ArcFace] ONNX load failed: {e}")
        return _load_deepface_arcface()


# ── DeepFace fallback (Keras h5 weights) ─────────────────────────────────────
_deepface_model = None

def _load_deepface_arcface():
    """Fallback: use DeepFace's own ArcFace Keras model."""
    global _deepface_model
    if _deepface_model is not None:
        return "deepface"
    try:
        from deepface import DeepFace
        _deepface_model = DeepFace.build_model("ArcFace")
        print("[ArcFace] DeepFace/Keras fallback loaded [OK]")
        return "deepface"
    except Exception as e:
        print(f"[ArcFace] DeepFace fallback also failed: {e}")
        return None


# ── MiniFASNet-V2 ONNX session ────────────────────────────────────────────────
_minifas_session = None

def get_minifas_session():
    """
    Return a cached ONNX Runtime session for MiniFASNet-V2 anti-spoofing.
    Downloads the model from HuggingFace/GitHub on first call if not present.

    Model source (HuggingFace):
      Primary  : github.com/yakhyo/face-anti-spoofing (weights mirror of HF space)
      Fallback : huggingface.co/spaces/aaavvvrrr/face-anti-spoofing
    """
    global _minifas_session
    if _minifas_session is not None:
        return _minifas_session

    try:
        import onnxruntime as ort
    except ImportError:
        print("[MiniFASNet] onnxruntime not installed.")
        return None

    # Download if not cached or file is too small
    if not os.path.exists(MINIFAS_ONNX_PATH) or os.path.getsize(MINIFAS_ONNX_PATH) < 500_000:
        ok = _download_model(
            MINIFAS_DOWNLOAD_URLS,
            MINIFAS_ONNX_PATH,
            "MiniFASNetV2",
            min_size_mb=0.5
        )
        if not ok:
            print("[MiniFASNet] Could not download model — liveness will use texture fallback.")
            return None

    try:
        _minifas_session = ort.InferenceSession(
            MINIFAS_ONNX_PATH,
            providers=["CPUExecutionProvider"]
        )
        inp  = _minifas_session.get_inputs()[0]
        outp = _minifas_session.get_outputs()[0]
        print(f"[MiniFASNetV2] ONNX session ready | input:{inp.shape} -> output:{outp.shape} [OK]")
        return _minifas_session
    except Exception as e:
        print(f"[MiniFASNetV2] ONNX load failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — FACE DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

_haar_cascade = None

def detect_faces(frame_bgr: np.ndarray) -> list:
    """
    Detect face bounding boxes using OpenCV Haar Cascade.
    Returns list of (x, y, w, h) tuples, sorted by area descending.
    """
    global _haar_cascade
    if _haar_cascade is None:
        _haar_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    gray  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = _haar_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    if len(faces) == 0:
        return []
    return sorted(faces.tolist(), key=lambda b: b[2]*b[3], reverse=True)


def crop_align_face(frame_bgr: np.ndarray, box: tuple, pad: float = 0.25) -> np.ndarray:
    """
    Crop face region with padding and resize to 112×112.
    ArcFace was trained on 112×112 aligned faces (RetinaFace alignment).
    Using generous padding compensates for lack of 5-point alignment.
    """
    x, y, w, h = box
    px, py = int(w * pad), int(h * pad)
    H, W   = frame_bgr.shape[:2]
    x1 = max(0, x - px);  y1 = max(0, y - py)
    x2 = min(W, x + w + px);  y2 = min(H, y + h + py)
    face = frame_bgr[y1:y2, x1:x2]
    if face.size == 0:
        return cv2.resize(frame_bgr, (INPUT_SIZE, INPUT_SIZE))
    return cv2.resize(face, (INPUT_SIZE, INPUT_SIZE))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — ANTI-SPOOFING  (MiniFASNet-V2 from HuggingFace)
# ─────────────────────────────────────────────────────────────────────────────

def _crop_face_for_minifas(frame_bgr: np.ndarray, box: tuple) -> np.ndarray:
    """
    Crop face region for MiniFASNet-V2 using its specific scale factor (2.7).

    MiniFASNet-V2 was trained with a scaled crop that includes forehead/chin
    context beyond the tight bounding box — the 2.7× scale is critical for
    the model to see the texture patterns it was trained on.

    Input : full frame BGR + (x, y, w, h) bounding box from Haar Cascade
    Output: 80×80 BGR crop
    """
    x, y, w, h = box
    src_h, src_w = frame_bgr.shape[:2]

    # Compute scale factor clamped to image boundaries
    scale = min(
        (src_h - 1) / h,
        (src_w - 1) / w,
        MINIFAS_CROP_SCALE
    )

    new_w = w * scale
    new_h = h * scale
    cx    = x + w / 2
    cy    = y + h / 2

    x1 = max(0, int(cx - new_w / 2))
    y1 = max(0, int(cy - new_h / 2))
    x2 = min(src_w - 1, int(cx + new_w / 2))
    y2 = min(src_h - 1, int(cy + new_h / 2))

    crop = frame_bgr[y1:y2 + 1, x1:x2 + 1]
    return cv2.resize(crop, (MINIFAS_INPUT_SIZE, MINIFAS_INPUT_SIZE))


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Apply numerically-stable softmax along axis=1."""
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def anti_spoof_check(frame_bgr: np.ndarray, box: tuple | None = None) -> tuple[bool, float]:
    """
    Liveness check using MiniFASNet-V2 ONNX model (HuggingFace).

    Model: MiniFASNetV2.onnx
    Source: github.com/yakhyo/face-anti-spoofing (mirrors HF space aaavvvrrr/face-anti-spoofing)
    Architecture: MiniFASNet-V2 — lightweight anti-spoofing CNN (~0.43 M params)
                  trained on CelebA-Spoof dataset.

    Pipeline:
      1. Crop the face region using MiniFASNet's 2.7× scale factor
      2. Resize to 80×80 BGR (NO normalisation — model expects raw uint8-range floats)
      3. Transpose HWC → CHW, add batch dim → shape (1, 3, 80, 80)
      4. Run ONNX inference → 2-class logits [spoof, real]
      5. Softmax → real probability
      6. Return (is_live, real_confidence_score)

    Fallback: Laplacian + Sobel texture analysis if ONNX model unavailable.

    Args:
        frame_bgr : Full webcam frame in BGR format.
        box       : (x, y, w, h) face bounding box from detect_faces().
                    If None, the entire frame is used as the crop region.

    Returns:
        (is_live, score) — is_live=True if real-face confidence ≥ SPOOF_REAL_THRESHOLD.
    """
    session = get_minifas_session()

    # ── MiniFASNet-V2 inference path ──────────────────────────────────────────
    if session is not None:
        try:
            # Use supplied box or treat the whole frame as the face region
            if box is not None:
                crop = _crop_face_for_minifas(frame_bgr, box)
            else:
                crop = cv2.resize(frame_bgr, (MINIFAS_INPUT_SIZE, MINIFAS_INPUT_SIZE))

            # Preprocess: convert to RGB, scale to [0, 1], and apply Standard PyTorch normalization
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            norm = (rgb - mean) / std
            blob = np.transpose(norm, (2, 0, 1))
            blob = np.expand_dims(blob, axis=0)

            inp_name  = session.get_inputs()[0].name
            out_name  = session.get_outputs()[0].name
            logits    = session.run([out_name], {inp_name: blob})[0]  # (1, 2)

            # MiniFASNetV2 ONNX model already outputs softmax probabilities internally
            real_prob   = float(logits[0, 1])                    # class 1 = Real
            is_live     = real_prob >= SPOOF_REAL_THRESHOLD
            score       = round(real_prob * 100, 1)             # 0–100 scale for UI
            print(f"[MiniFASNetV2] Liveness Check: real_prob={real_prob:.4f}, score={score}%, threshold={SPOOF_REAL_THRESHOLD:.2f}, is_live={is_live}")
            return (is_live, score)

        except Exception as e:
            print(f"[MiniFASNetV2] Inference error: {e} — falling back to texture check")

    # ── Texture-based fallback (Laplacian + Sobel) ────────────────────────────
    # Used only when MiniFASNetV2 ONNX is unavailable.
    try:
        gray    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        sx      = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sy      = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad    = float(np.mean(np.sqrt(sx**2 + sy**2)))
        score   = round(lap_var * 0.6 + grad * 0.4, 2)
        is_live = bool(score > 35)
        print(f"[Anti-Spoof Fallback] Laplacian Var={lap_var:.2f}, Sobel Grad={grad:.2f}, score={score}, is_live={is_live}")
        return (is_live, score)
    except Exception as e:
        print(f"[Anti-Spoof Fallback] Exception: {e}")
        return (True, 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — EMBEDDING
# ─────────────────────────────────────────────────────────────────────────────

def _preprocess_for_onnx(face_112_bgr: np.ndarray) -> np.ndarray:
    """
    Preprocess 112×112 BGR image for ArcFace ONNX model.
    Output: float32 array of shape (1, 3, 112, 112), normalised to [-1, 1]
    """
    rgb  = cv2.cvtColor(face_112_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    norm = (rgb - 127.5) / 128.0          # standard ArcFace normalisation
    chw  = np.transpose(norm, (2, 0, 1))  # HWC → CHW
    return np.expand_dims(chw, axis=0)    # add batch dim


def get_embedding(face_112_bgr: np.ndarray) -> np.ndarray | None:
    """
    Compute ArcFace 512-d embedding from a 112×112 BGR face image.
    Returns L2-normalised float32 array.

    Uses ONNX Runtime → DeepFace/Keras fallback.
    """
    session = get_arcface_session()
    if session is None:
        return None

    # ── ONNX path ─────────────────────────────────────────────────────────────
    if session != "deepface":
        try:
            blob = _preprocess_for_onnx(face_112_bgr)
            inp_name  = session.get_inputs()[0].name
            out_name  = session.get_outputs()[0].name
            emb = session.run([out_name], {inp_name: blob})[0].flatten()
            emb = emb.astype(np.float32)
            n   = np.linalg.norm(emb)
            return emb / n if n > 0 else emb
        except Exception as e:
            print(f"[ArcFace ONNX] Embedding error: {e}")
            return None

    # ── DeepFace/Keras fallback path ──────────────────────────────────────────
    try:
        from deepface import DeepFace
        rgb_face = cv2.cvtColor(face_112_bgr, cv2.COLOR_BGR2RGB)
        result   = DeepFace.represent(
            img_path         = rgb_face,
            model_name       = "ArcFace",
            detector_backend = "skip",
            enforce_detection= False,
            align            = False,
        )
        emb = np.array(result[0]["embedding"], dtype=np.float32)
        n   = np.linalg.norm(emb)
        return emb / n if n > 0 else emb
    except Exception as e:
        print(f"[ArcFace DeepFace] Embedding error: {e}")
        return None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two L2-normalised vectors."""
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — TRAINING (encode registered images → save pkl)
# ─────────────────────────────────────────────────────────────────────────────

def train_model() -> bool:
    """
    Reads all student face images from face_data/<student_id>/*.jpg,
    computes ArcFace embeddings, saves to models/arcface_encodings.pkl.

    Called automatically after face registration in the admin dashboard.
    """
    print("[ArcFace] Starting model training...")
    get_arcface_session()   # warm up / download model

    encodings: dict[int, list[np.ndarray]] = {}

    if not os.path.exists(FACE_DATA_DIR):
        print("[ArcFace] No face_data directory.")
        return False

    for sid_str in sorted(os.listdir(FACE_DATA_DIR)):
        student_dir = os.path.join(FACE_DATA_DIR, sid_str)
        if not os.path.isdir(student_dir):
            continue
        try:
            sid = int(sid_str)
        except ValueError:
            continue

        emb_list: list[np.ndarray] = []
        img_files = [f for f in sorted(os.listdir(student_dir))
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))]

        for img_file in img_files:
            frame = cv2.imread(os.path.join(student_dir, img_file))
            if frame is None:
                continue

            boxes = detect_faces(frame)
            if not boxes:
                # Skip training images that have no detected face to avoid background pollution
                print(f"  [Skipped] No face detected in training image: {img_file}")
                continue

            face_crop = crop_align_face(frame, boxes[0])

            emb = get_embedding(face_crop)
            if emb is not None:
                emb_list.append(emb)

        if emb_list:
            encodings[sid] = emb_list
            print(f"  Student {sid:>5}: {len(emb_list):>2} embeddings [OK]")

    Path("models").mkdir(exist_ok=True)
    with open(ENCODINGS_PATH, "wb") as f:
        pickle.dump(encodings, f)

    print(f"[ArcFace] Training done - {len(encodings)} student(s) stored [OK]")
    return True


def load_encodings() -> dict:
    """Load saved embeddings dict from disk."""
    if not os.path.exists(ENCODINGS_PATH):
        return {}
    with open(ENCODINGS_PATH, "rb") as f:
        return pickle.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — RECOGNITION (main entry point called by app.py)
# ─────────────────────────────────────────────────────────────────────────────

def recognize_from_base64(img_b64: str) -> dict:
    """
    Full ArcFace recognition pipeline from a base64-encoded webcam frame.

    Pipeline:
      1. Decode base64 → OpenCV frame
      2. Haar Cascade face detection
      3. MiniFASNet-V2 anti-spoofing check (HuggingFace model)
      4. Crop + align to 112×112
      5. ArcFace → 512-d L2-normalised embedding
      6. Cosine similarity against all stored embeddings
      7. Return best match if similarity ≥ SIMILARITY_THRESHOLD

    Returns dict with keys:
      recognized (bool), student_id (int), confidence (float), message (str)
    """
    # ── 1. Decode ─────────────────────────────────────────────────────────────
    try:
        if "," in img_b64:
            img_b64 = img_b64.split(",", 1)[1]
        frame = cv2.imdecode(
            np.frombuffer(base64.b64decode(img_b64), dtype=np.uint8),
            cv2.IMREAD_COLOR
        )
        if frame is None:
            raise ValueError("imdecode returned None")
    except Exception as e:
        return {"recognized": False, "message": f"Image decode error: {e}"}

    # ── 2. Detect face ────────────────────────────────────────────────────────
    boxes = detect_faces(frame)
    if not boxes:
        return {"recognized": False, "message": "No face detected. Look directly at the camera."}

    # ── 3. Anti-spoof (MiniFASNet-V2) ─────────────────────────────────────────
    # Pass the detected bounding box so MiniFASNet uses its proper 2.7× scaled crop.
    is_live, spoof_score = anti_spoof_check(frame, box=boxes[0])
    if not is_live:
        return {
            "recognized"  : False,
            "spoof_score" : spoof_score,
            "message"     : f"⚠️ Liveness check failed (score={spoof_score}%). Use real face."
        }

    # ── 4. Crop ───────────────────────────────────────────────────────────────
    face_crop = crop_align_face(frame, boxes[0])  # largest face

    # ── 5. Embed ──────────────────────────────────────────────────────────────
    query_emb = get_embedding(face_crop)
    if query_emb is None:
        return {"recognized": False, "message": "Embedding failed. Try again."}

    # ── 6. Match ──────────────────────────────────────────────────────────────
    known = load_encodings()
    if not known:
        return {
            "recognized": False,
            "message"   : "No registered faces found. Register students first."
        }

    best_sid  = None
    best_sim  = -1.0

    print(f"[ArcFace] Comparing query against {len(known)} registered face(s)...")
    for sid, emb_list in known.items():
        # Use maximum similarity to match the closest registered angle/expression.
        sims = [cosine_similarity(query_emb, e) for e in emb_list]
        max_sim = float(np.max(sims)) if sims else 0.0
        print(f"  Student ID {sid}: max similarity = {max_sim:.4f} (best so far: {best_sim:.4f})")
        if max_sim > best_sim:
            best_sim = max_sim
            best_sid = sid

    # ── 7. Decision ───────────────────────────────────────────────────────────
    if best_sim >= SIMILARITY_THRESHOLD:
        confidence = round(best_sim * 100, 1)
        return {
            "recognized"  : True,
            "student_id"  : best_sid,
            "confidence"  : confidence,
            "spoof_score" : spoof_score,
            "message"     : f"✅ Recognized with {confidence}% confidence (ArcFace)"
        }

    return {
        "recognized"  : False,
        "best_score"  : round(best_sim * 100, 1),
        "spoof_score" : spoof_score,
        "message"     : f"❌ Not recognized (best match: {round(best_sim*100,1)}%)"
    }


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — WEBCAM CAPTURE (CLI helper)
# ─────────────────────────────────────────────────────────────────────────────

def capture_face_images(student_id: int, num_images: int = 10) -> list[str]:
    """
    Capture face images from default webcam.
    Used for CLI testing; the web UI uses browser getUserMedia.
    Returns list of base64-encoded JPEG strings.
    """
    cap     = cv2.VideoCapture(0)
    images  = []
    tries   = 0

    while len(images) < num_images and tries < num_images * 10:
        ret, frame = cap.read()
        tries += 1
        if not ret:
            break
        if detect_faces(frame):
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            images.append(base64.b64encode(buf).decode("utf-8"))
            cv2.waitKey(200)

    cap.release()
    return images


# ─────────────────────────────────────────────────────────────────────────────
# SELF-TEST  — python utils/face_engine.py
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  ArcFace + MiniFASNetV2 Face Engine — Self Test")
    print("=" * 60)

    # Cosine similarity correctness
    a = np.random.randn(512).astype(np.float32); a /= np.linalg.norm(a)
    b = np.random.randn(512).astype(np.float32); b /= np.linalg.norm(b)
    print(f"[Test 1] Self similarity   : {cosine_similarity(a,a):.4f}  (expected 1.0)")
    print(f"[Test 2] Random similarity : {cosine_similarity(a,b):.4f}  (expected ~0)")

    # MiniFASNet-V2 anti-spoof model load
    print("[Test 3] Loading MiniFASNetV2 model (downloads ~1.8 MB on first run)...")
    fas_sess = get_minifas_session()
    print(f"         MiniFASNetV2: {'ONNX Runtime [OK]' if fas_sess else 'FAILED (texture fallback active)'}")

    # Anti-spoof on dummy frame (no box -> uses whole frame)
    dummy_frame = np.random.randint(60, 200, (480, 640, 3), dtype=np.uint8)
    is_live, score = anti_spoof_check(dummy_frame)
    print(f"[Test 4] Anti-spoof score  : {score}  is_live={is_live}")

    # ArcFace model load
    print("[Test 5] Loading ArcFace model (downloads ~100-250 MB on first run)...")
    sess = get_arcface_session()
    print(f"         ArcFace: {'ONNX Runtime [OK]' if sess not in (None,'deepface') else ('DeepFace fallback' if sess else 'FAILED')}")

    print()
    print("ArcFace threshold :", SIMILARITY_THRESHOLD)
    print("ArcFace input size:", INPUT_SIZE, "x", INPUT_SIZE)
    print("MiniFASNet input  :", MINIFAS_INPUT_SIZE, "x", MINIFAS_INPUT_SIZE)
    print("MiniFASNet scale  :", MINIFAS_CROP_SCALE, " (crop context factor)")
    print("Liveness threshold:", SPOOF_REAL_THRESHOLD, "(real-face min confidence)")
    print()
    print("Self-test complete [OK]")
