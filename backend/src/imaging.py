import io
from typing import Optional
import cv2
import numpy as np
from PIL import Image

MAX_PIXELS = 40_000_000

def preprocess_image(contents: bytes, target: int = 512) -> Optional[np.ndarray]:
    try:
        with Image.open(io.BytesIO(contents)) as im:
            if im.width * im.height > MAX_PIXELS:
                return None
    except Exception:
        return None
    arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    oh, ow = img.shape[:2]
    side = min(oh, ow)
    y0 = (oh - side) // 2
    x0 = (ow - side) // 2
    crop = img[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (target, target), interpolation=cv2.INTER_LANCZOS4)