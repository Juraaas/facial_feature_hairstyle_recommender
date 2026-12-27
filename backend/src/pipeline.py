from src.features import extract_features
from src.face_traits import interpret_face, neutral_hairline_y
from src.rules import apply_rules
from src.recommender import generate_recommendations
from src.validation import validate_landmarks, validate_features
from src.logger import get_logger
from src.quality import assess_quality
from src.hair_segmentation import segment_face, find_hairline_y
from src.geometry import FaceGeometry
from src.hair_classifier import classify_hair
from src.tta import average_with_mirror

log = get_logger(__name__)
HAIRLINE_RATIO_MIN = 0.85
HAIRLINE_RATIO_MAX = 2.0

def run_pipeline(img, detector, gender=None, lang="pl", debug_rules=False, use_llm=True):
    landmarks = detector.detect(img)
    lm_check = validate_landmarks(landmarks)

    if not lm_check.valid:
        log.error(f"Landmarks validation failed: {lm_check.error}")
        return None, None, None, None, None, None, None
    
    quality = assess_quality(landmarks, img)

    if quality.blocking:
        log.warning(f"Quality check blocked: {quality.blocking}")
        return None, None, None, None, None, quality, None
    
    hair_mask, skin_mask = segment_face(img)
    geo_temp = FaceGeometry(landmarks)
    face_w_px = geo_temp.face_width()
    face_cx = float((landmarks[234][0] + landmarks[454][0]) / 2)
    hairline_y = find_hairline_y(hair_mask, face_w_px, skin_mask=skin_mask,
                                 brow_y=geo_temp.brow_line_y(), center_x=face_cx)

    if hairline_y is not None and face_w_px:
        ratio = (float(geo_temp.chin()[1]) - float(hairline_y)) / face_w_px
        if not (HAIRLINE_RATIO_MIN <= ratio <= HAIRLINE_RATIO_MAX):
            log.warning("HAIRLINE_REJECTED ratio=%.3f (dozwolone %.2f-%.2f), używam punktu z MediaPipe",
                        ratio, HAIRLINE_RATIO_MIN, HAIRLINE_RATIO_MAX)
            hairline_y = None

    hairline_known = hairline_y is not None
    if not hairline_known:
        hairline_y = neutral_hairline_y(geo_temp.brow_line_y(), float(geo_temp.chin()[1]),
                                        "Woman" if gender == "Woman" else "Man")
    features = extract_features(landmarks, hairline_y=hairline_y)
    features = average_with_mirror(img, detector, features, hairline_y)
    feat_check = validate_features(features)

    if not feat_check.valid:
        log.error(f"Feature validation failed: {feat_check.error}")
        return None, None, None, None, None, quality, None
    
    log.info(f"Features extracted: { {k: f'{v:.3f}' for k, v in features.items()} }")
    
    hair_result = classify_hair(img, hair_mask, gender=gender or "Man", landmarks=landmarks)
    log.info(f"Hair: type={hair_result['hair_type']} "
             f"({hair_result['hair_conf']:.2f}), "
             f"hairline={hair_result['hairline']} "
             f"({hair_result['hairline_conf']:.2f}), "
             f"coverage={hair_result['coverage']:.3f}")
    
    traits = interpret_face(features, gender="Woman" if gender == "Woman" else "Man", hairline_known=hairline_known)
    for key in ("hair_type", "hairline", "coverage"):
        if hair_result.get(key) is not None:
            traits[key] = hair_result[key]    

    if debug_rules:
        debug_result = apply_rules(traits, gender=gender or "Man", debug=True)
        scores = debug_result["scores"]
        log.debug("RULES gender=%s traits=%s trace=%s", gender or "Man", traits, debug_result["trace"])

    else:
        scores = apply_rules(traits, gender=gender or "Man")

    if gender == "Woman":
        recs = generate_recommendations(scores, traits, gender="Woman", hairstyles_path="data/hairstyles_female.json", lang=lang, use_llm=use_llm)
    else:
        recs = generate_recommendations(scores, traits, gender="Man", hairstyles_path="data/hairstyles.json", lang=lang, use_llm=use_llm)

    return landmarks, features, traits, scores, recs, quality, hair_mask