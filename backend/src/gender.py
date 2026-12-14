import cv2
import numpy as np
from src.logger import get_logger
log = get_logger(__name__)

_app = None

def get_app():
    global _app
    if _app is None:
        import insightface
        _app = insightface.app.FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"])
        _app.prepare(ctx_id=0, det_size=(640, 640))
    return _app

def detect_gender(img) -> str:
    try:
        app = get_app()
        pad = int(0.30 * min(img.shape[:2]))
        padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(127, 127, 127))
        faces = app.get(padded)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        sex = getattr(face, 'sex', None)
        if sex is not None:
            return "Woman" if sex == "F" else "Man"

        g = int(face.gender)
        return "Woman" if g == 0 else "Man"

    except Exception:
        log.warning("Gender detection failed", exc_info=True)
        return None