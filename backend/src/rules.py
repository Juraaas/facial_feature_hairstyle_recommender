import math

STRONG = 3
MEDIUM = 2
WEAK = 1
CAP = 5.0
FEMALE_DIMS = {"layers", "updo", "curtain_fringe"}


def _base_scores(gender):
    scores = {
        "volume_top": 0.0,
        "volume_sides": 0.0,
        "longer_hair": 0.0,
        "fringe": 0.0,
        "clean_lines": 0.0,
        "textured_top": 0.0,
        "soft_texture": 0.0,
    }
    if gender == "Woman":
        scores.update({"layers": 0.0, "updo": 0.0, "curtain_fringe": 0.0})
    else:
        scores["short_sides"] = 0.0
    return scores


def _snapshot_scores(scores):
    return dict(scores)


def _score_delta(before, after):
    return {
        key: round(after.get(key, 0) - before.get(key, 0), 3)
        for key in before.keys() | after.keys()
        if abs(after.get(key, 0) - before.get(key, 0)) > 1e-9
    }


def _sig(traits, key, pos, neg=None):
    v = traits.get(f"sig_{key}")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    c = traits.get(key)
    if c == pos:
        return 1.0
    if neg is not None and c == neg:
        return -1.0
    return 0.0


def apply_rules(traits, gender="Man", debug=False):
    sc = _base_scores(gender)
    F = gender == "Woman"

    def add(dim, w):
        sc[dim] += w

    fl = _sig(traits, "face_length", "long", "short")
    L, S = max(fl, 0.0), max(-fl, 0.0)
    jw = _sig(traits, "jaw", "wide", "narrow")
    W, N = max(jw, 0.0), max(-jw, 0.0)
    fh = _sig(traits, "forehead", "high", "low")
    H, Lw = max(fh, 0.0), max(-fh, 0.0)
    ch = _sig(traits, "chin", "prominent", "recessed")
    P, R = max(ch, 0.0), max(-ch, 0.0)
    lf = _sig(traits, "lower_face", "long", "short")
    LL, LS = max(lf, 0.0), max(-lf, 0.0)
    ec = max(_sig(traits, "eyes", "close"), 0.0)
    asym = max(_sig(traits, "symmetry", "low"), 0.0)

    add("volume_sides", STRONG * L - WEAK * S)
    add("fringe", STRONG * L - WEAK * S)
    add("volume_top", -MEDIUM * L + STRONG * S)
    add("longer_hair", -(WEAK if F else MEDIUM) * L + (STRONG if F else MEDIUM) * S)
    if F:
        add("curtain_fringe", MEDIUM * L)
        add("layers", MEDIUM * L)
        add("updo", -MEDIUM * L + MEDIUM * S)

    add("soft_texture", MEDIUM * W + WEAK * N)
    add("longer_hair", (MEDIUM if F else WEAK) * W)
    add("clean_lines", -WEAK * W)
    add("volume_sides", -MEDIUM * W + STRONG * N)
    if F:
        add("layers", WEAK * W + WEAK * N)
        add("curtain_fringe", WEAK * W)
    else:
        add("volume_top", WEAK * W)

    add("volume_sides", WEAK * ec)

    add("soft_texture", WEAK * LL)
    add("clean_lines", WEAK * LS)
    add("longer_hair", -WEAK * LS)
    if F:
        add("layers", WEAK * LL)
    else:
        add("short_sides", -WEAK * LL)

    add("soft_texture", MEDIUM * P)
    add("longer_hair", WEAK * P - WEAK * R)
    add("clean_lines", -WEAK * P + WEAK * R)
    if F:
        add("layers", WEAK * P)
        add("updo", WEAK * R)
    else:
        add("textured_top", WEAK * P - WEAK * R)

    add("fringe", STRONG * H - STRONG * Lw)
    add("volume_top", -MEDIUM * H + WEAK * Lw)
    if F:
        add("curtain_fringe", WEAK * H - WEAK * Lw)
        add("updo", -WEAK * H + WEAK * Lw)
    else:
        add("textured_top", WEAK * Lw)

    ht = traits.get("hair_type")
    if ht == "curly":
        add("soft_texture", MEDIUM)
        add("textured_top", MEDIUM)
        add("clean_lines", -WEAK)
        add("longer_hair", -WEAK)
    elif ht == "straight":
        add("clean_lines", WEAK)
    elif ht == "wavy":
        add("soft_texture", WEAK)
        add("longer_hair", WEAK)
    elif ht == "coily":
        add("soft_texture", STRONG)
        add("textured_top", MEDIUM)
        add("volume_top", WEAK)
        add("clean_lines", -WEAK)
        add("longer_hair", -WEAK)

    hl = traits.get("hairline")
    if hl == "receding":
        add("textured_top", WEAK)
        add("fringe", -STRONG)
        add("volume_top", -WEAK)
    elif hl == "uneven":
        add("fringe", -MEDIUM)
        add("soft_texture", WEAK)

    trace = {}
    if debug:
        trace["base"] = _snapshot_scores(sc)

    _apply_interaction_rules(sc, F, L, S, W, N, H, P, R, asym)
    if debug:
        trace["after_interactions"] = _snapshot_scores(sc)

    _apply_symmetry_modulation(sc, F, asym)
    if debug:
        trace["after_symmetry"] = _snapshot_scores(sc)

    sc = _saturate(sc)
    if debug:
        trace["after_saturation"] = _snapshot_scores(sc)

    _apply_hard_constraints(sc, traits)
    if debug:
        trace["after_constraints"] = _snapshot_scores(sc)

    before_clamp = _snapshot_scores(sc)
    sc = clamp_scores(sc)

    if debug:
        trace["after_clamp"] = _snapshot_scores(sc)
        stages = [
            ("interactions", "base", "after_interactions"),
            ("symmetry", "after_interactions", "after_symmetry"),
            ("saturation", "after_symmetry", "after_saturation"),
            ("constraints", "after_saturation", "after_constraints"),
            ("clamp", "after_constraints", "after_clamp"),
        ]
        trace["deltas"] = {name: _score_delta(trace[b], trace[a]) for name, b, a in stages}
        trace["clamped_dimensions"] = {
            key: {"before": before_clamp[key], "after": sc[key]}
            for key in before_clamp if abs(before_clamp[key] - sc[key]) > 1e-9
        }
        return {"scores": sc, "trace": trace}

    return sc


def _apply_interaction_rules(sc, F, L, S, W, N, H, P, R, asym):
    m = min(L, H)
    sc["volume_sides"] += WEAK * m
    if F:
        sc["curtain_fringe"] += WEAK * m
    else:
        sc["textured_top"] += WEAK * m

    m = min(L, N) 
    sc["soft_texture"] += WEAK * m

    m = min(S, N) 
    sc["volume_top"] += WEAK * m
    sc["volume_sides"] -= WEAK * m

    m = min(W, P)
    sc["soft_texture"] += WEAK * m
    sc["clean_lines"] -= WEAK * m

    m = min(N, R)
    sc["volume_sides"] += WEAK * m
    sc["soft_texture"] += WEAK * m

    m = min(asym, W)
    sc["soft_texture"] += WEAK * m
    sc["clean_lines"] -= WEAK * m
    return sc


def _apply_symmetry_modulation(sc, F, asym):
    if asym <= 0:
        return sc
    if F:
        texture = ["soft_texture", "volume_sides", "fringe", "curtain_fringe", "layers"]
        clean = ["clean_lines", "updo"]
    else:
        texture = ["soft_texture", "volume_sides", "fringe", "textured_top"]
        clean = ["clean_lines", "short_sides"]
    for k in texture:
        sc[k] *= 1.0 + 0.15 * asym
    for k in clean:
        sc[k] *= 1.0 - 0.15 * asym
    return sc


def _saturate(sc):
    return {k: CAP * math.tanh(v / CAP) for k, v in sc.items()}


def _apply_hard_constraints(sc, traits):
    if traits.get("hairline") == "receding":
        sc["fringe"] = min(sc["fringe"], -2)
    return sc


def clamp_scores(scores, min_score=-5, max_score=10):
    if scores is None:
        raise ValueError("clamp_scores received None")
    return {k: max(min_score, min(max_score, v)) for k, v in scores.items()}