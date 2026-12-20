import numpy as np
import cv2
from PIL import Image

from src.logger import get_logger

log = get_logger(__name__)

HAIR_CLASS = 13
SKIN_CLASS = 1

HL_COLUMNS = 15
HL_HALF_SPAN = 0.18
HL_MIN_COLUMNS = 5
HL_MIN_VISIBLE = 0.22
HL_MAX_SPREAD = 0.25
HL_BRIDGE = 0.05

_processor = None
_model = None


def load_segmentation_model():
    global _processor, _model
    if _processor is None:
        from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        _processor = SegformerImageProcessor.from_pretrained("jonathandinu/face-parsing")
        _model = SegformerForSemanticSegmentation.from_pretrained("jonathandinu/face-parsing")
    return _processor, _model


def segment_face(img_bgr):
    try:
        import torch
        processor, model = load_segmentation_model()

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        h, w = img_bgr.shape[:2]

        inputs = processor(images=pil_img, return_tensors="pt")

        with torch.no_grad():
            outputs = model(**inputs)

        upsampled = torch.nn.functional.interpolate(
            outputs.logits, size=(h, w), mode="bilinear", align_corners=False,
        )
        seg_map = upsampled.argmax(dim=1).squeeze().numpy()

        hair_mask = (seg_map == HAIR_CLASS).astype(np.uint8) * 255
        skin_mask = (seg_map == SKIN_CLASS).astype(np.uint8) * 255

        return hair_mask, skin_mask
    except Exception as e:
        log.error("SEGMENTATION_FAILED %s: %s", type(e).__name__, e)
        return None, None


def find_hairline_y_legacy(hair_mask, face_width_px):
    if hair_mask is None:
        return None

    h, w = hair_mask.shape

    search_region = hair_mask[:h // 2, :]
    hairline_points = []
    step = max(1, w // 40)

    for x in range(w // 4, 3 * w // 4, step):
        col = search_region[:, x]
        hair_pixels = np.where(col > 0)[0]
        if len(hair_pixels) > 0:
            hairline_points.append((x, int(np.max(hair_pixels))))

    if len(hairline_points) < 3:
        return None

    return int(np.median([p[1] for p in hairline_points]))


def find_hairline_y(hair_mask, face_width_px, skin_mask=None, brow_y=None, center_x=None):
    if hair_mask is None:
        return None
    if skin_mask is None or brow_y is None or center_x is None or not face_width_px:
        return find_hairline_y_legacy(hair_mask, face_width_px)

    h, w = hair_mask.shape[:2]
    fw = float(face_width_px)
    skin = skin_mask > 0
    hair = hair_mask > 0

    brow = int(round(brow_y))
    gap_tol = max(3, int(round(0.012 * fw)))  
    start = brow - max(2, int(round(0.02 * fw)))     
    skip_max = max(6, int(round(0.07 * fw)))        
    bridge = max(gap_tol, int(round(HL_BRIDGE * fw)))  

    tops, visible = [], []
    for xf in np.linspace(center_x - HL_HALF_SPAN * fw, center_x + HL_HALF_SPAN * fw, HL_COLUMNS):
        x = int(round(xf))
        y = start
        if not (0 < y < h and 0 <= x < w):
            continue

        steps = 0
        while y > 0 and not skin[y, x] and steps < skip_max:
            y -= 1
            steps += 1
        if not skin[y, x]:
            continue

        top, miss, yy = y, 0, y
        while yy > 0:
            yy -= 1
            if skin[yy, x]:
                top, miss = yy, 0
            else:
                miss += 1
                if miss > (bridge if hair[yy, x] else gap_tol):
                    break

        if top <= gap_tol:
            continue
        if not hair[max(0, top - gap_tol - 3):top, x].any():
            continue
        tops.append(top)
        visible.append(brow - top)

    if len(tops) < HL_MIN_COLUMNS:
        return None
    if float(np.median(visible)) < HL_MIN_VISIBLE * fw:
        return None
    p10, p90 = np.percentile(tops, [10, 90])
    if (p90 - p10) > HL_MAX_SPREAD * fw:
        return None
    return int(np.median(tops))


def get_hair_coverage(hair_mask):
    if hair_mask is None:
        return 0.0
    return np.sum(hair_mask > 0) / hair_mask.size