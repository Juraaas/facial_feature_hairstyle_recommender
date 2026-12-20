from src import calibration as cal

CLASS_AT = 0.5
VIS_START, VIS_FULL = 0.26, 0.38


def _anchors(gender, feature):
    table = cal.ANCHORS.get(gender) or cal.ANCHORS["Man"]
    return table[feature]


def _ramp(x, start, full):
    if full == start:
        return 0.0
    return min(1.0, max(0.0, (x - start) / (full - start)))


def _two_sided(x, a):
    return _ramp(x, a["p50"], a["p90"]) - _ramp(x, a["p50"], a["p10"])


def _cls(s, pos, neg, neutral):
    if s >= CLASS_AT:
        return pos
    if s <= -CLASS_AT:
        return neg
    return neutral


def _band(x, a, hi, lo, mid):
    return hi if x > a["p75"] else lo if x < a["p25"] else mid


def neutral_hairline_y(brow_y, chin_y, gender):
    u = _anchors(gender, "upper_third")["p50"]
    return float(brow_y - (u / (1.0 - u)) * (chin_y - brow_y))


def interpret_face(features, gender="Man", hairline_known=True):
    g = gender if gender in cal.ANCHORS else "Man"
    f = features
    core = f.get("core_ratio")
    if core is None:
        core = f["face_ratio"] * (1.0 - f["upper_third"])

    traits, sig = {}, {}

    sig["face_length"] = _two_sided(core, _anchors(g, "core_ratio"))
    traits["face_length"] = _cls(sig["face_length"], "long", "short", "balanced")

    sig["jaw"] = _two_sided(f["jaw_ratio"], _anchors(g, "jaw_ratio"))
    traits["jaw"] = _cls(sig["jaw"], "wide", "narrow", "normal")

    sig["lower_face"] = _two_sided(f["lower_face_ratio"], _anchors(g, "lower_face_ratio"))
    traits["lower_face"] = _cls(sig["lower_face"], "long", "short", "normal")

    sig["chin"] = _two_sided(f["chin_prominence"], _anchors(g, "chin_prominence"))
    traits["chin"] = _cls(sig["chin"], "prominent", "recessed", "normal")

    if hairline_known:
        visible = f["upper_third"] * f["face_ratio"]
        conf = _ramp(visible, VIS_START, VIS_FULL)
        sig["forehead"] = _two_sided(f["upper_third"], _anchors(g, "upper_third")) * conf
    else:
        sig["forehead"] = 0.0
    traits["forehead"] = _cls(sig["forehead"], "high", "low", "normal")

    a = _anchors(g, "eye_ratio")
    sig["eyes"] = _ramp(f["eye_ratio"], a["p50"], a["p10"])
    traits["eyes"] = ("close" if sig["eyes"] >= CLASS_AT
                      else "wide" if _ramp(f["eye_ratio"], a["p50"], a["p90"]) >= CLASS_AT else "normal")

    a = _anchors(g, "symmetry")
    sig["symmetry"] = _ramp(f["symmetry"], a["p50"], a["p90"])
    sig["sym_high"] = _ramp(f["symmetry"], a["p50"], a["p10"])
    traits["symmetry"] = "low" if sig["symmetry"] >= CLASS_AT else ("high" if sig["sym_high"] >= CLASS_AT else "medium")

    traits["jaw_height"] = _band(f["jaw_to_height"], _anchors(g, "jaw_to_height"), "high", "low", "normal")
    traits["lips"] = _band(f["lip_ratio"], _anchors(g, "lip_ratio"), "wide", "narrow", "normal")
    traits["nose"] = _band(f["nose_position"], _anchors(g, "nose_position"), "upper-dominant", "lower-dominant", "balanced")
    traits["face_shape_type"] = _band(f["cheekbone_to_jaw"], _anchors(g, "cheekbone_to_jaw"), "triangle", "square", "oval")

    u, m, l = f["upper_third"], f["middle_third"], f["lower_third"]
    thirds = {"upper": u, "middle": m, "lower": l}
    dominant = max(thirds, key=thirds.get)
    traits["dominant_third"] = dominant if thirds[dominant] > 0.38 else "balanced"
    if u > 0.35 and l < 0.34:
        traits["thirds_vertical"] = "top_heavy"
    elif u < 0.27 and l > 0.38:
        traits["thirds_vertical"] = "bottom_heavy"
    else:
        traits["thirds_vertical"] = "balanced"
    max_dev = max(abs(u - 0.333), abs(m - 0.333), abs(l - 0.333))
    traits["thirds_balance"] = "balanced" if max_dev < 0.05 else "slight_imbalance" if max_dev < 0.10 else "imbalanced"

    traits.update({f"sig_{k}": round(float(v), 4) for k, v in sig.items()})
    traits.setdefault("hair_type", None)
    traits.setdefault("hairline", None)
    return traits