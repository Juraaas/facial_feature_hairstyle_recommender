import math
import cv2

KEEP_ORIGINAL = {"thirds_balance"}


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def average_with_mirror(img, detector, features, hairline_y, extract=None):
    try:
        if extract is None:
            from src.features import extract_features as extract
        landmarks = detector.detect(cv2.flip(img, 1))
        if landmarks is None:
            return features
        mirrored = extract(landmarks, hairline_y=hairline_y)
    except Exception:
        return features

    averaged = dict(features)
    for key, value in features.items():
        other = mirrored.get(key)
        if key in KEEP_ORIGINAL or not _is_number(value) or not _is_number(other):
            continue
        averaged[key] = (float(value) + float(other)) / 2.0
    return averaged