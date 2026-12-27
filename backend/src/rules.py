import math

STRONG = 3
MEDIUM = 2
WEAK = 1

CAP = 5.0
IMB_START = 0.30

ACCENT = {
    "jaw_wide": {"Man": {"clean_lines": 3.0, "short_sides": 2.0, "volume_top": 2.0},
                 "Woman": {"clean_lines": 2.0, "volume_top": 1.0}},
    "chin_prominent": {"Man": {"clean_lines": 2.0, "short_sides": 1.0},
                       "Woman": {"clean_lines": 1.0}},
    "symmetry_high": {"Man": {"clean_lines": 1.0, "asymmetry": -1.0},
                      "Woman": {"clean_lines": 1.0, "asymmetry": -1.0}},
}


def _base_scores(gender):
    scores = {
        "volume_top": 0.0,
        "volume_sides": 0.0,
        "longer_hair": 0.0,
        "fringe": 0.0,
        "curtain_fringe": 0.0,
        "layers": 0.0,
        "clean_lines": 0.0,
        "soft_texture": 0.0,
        "textured_top": 0.0,
        "asymmetry": 0.0,
    }

    if gender == "Woman":
        scores["updo"] = 0.0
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


def _sym_high(traits):
    v = traits.get("sig_sym_high")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return 1.0 if traits.get("symmetry") == "high" else 0.0


def apply_rules(traits, gender="Man", debug=False):
    sc = _base_scores(gender)
    F = gender == "Woman"
    g = "Woman" if F else "Man"

    def add(dim, w):
        if dim in sc:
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
    symh = _sym_high(traits)

    imbalance = min(1.0, max(0.0, (max(L, H, LL, asym) - IMB_START) / (1.0 - IMB_START)))
    B = 1.0 - imbalance

    add("volume_sides", STRONG * L - WEAK * S)
    add("fringe", STRONG * L - WEAK * S)
    add("volume_top", -MEDIUM * L + STRONG * S)
    add("longer_hair", -(WEAK if F else MEDIUM) * L + (STRONG if F else MEDIUM) * S)
    add("curtain_fringe", MEDIUM * L)
    add("layers", MEDIUM * L)
    add("updo", -MEDIUM * L + MEDIUM * S)

    add("fringe", STRONG * H - STRONG * Lw)
    add("curtain_fringe", WEAK * H - WEAK * Lw)
    add("volume_top", -MEDIUM * H + WEAK * Lw)
    add("updo", -WEAK * H + WEAK * Lw)
    add("textured_top", WEAK * Lw if not F else 0.0)

    add("volume_sides", STRONG * N)
    add("soft_texture", WEAK * N)
    add("layers", WEAK * N)

    for dim, w in ACCENT["jaw_wide"][g].items():
        add(dim, w * W * B)
    corr = W * (1.0 - B)
    add("soft_texture", MEDIUM * corr)
    add("longer_hair", (MEDIUM if F else WEAK) * corr)
    add("clean_lines", -WEAK * corr)
    add("volume_sides", -MEDIUM * corr)
    add("layers", WEAK * corr)
    add("curtain_fringe", WEAK * corr)

    for dim, w in ACCENT["chin_prominent"][g].items():
        add(dim, w * P * B)
    corr = P * (1.0 - B)
    add("soft_texture", MEDIUM * corr)
    add("longer_hair", WEAK * corr)
    add("clean_lines", -WEAK * corr)
    add("layers", WEAK * corr)
    add("textured_top", WEAK * corr if not F else 0.0)

    add("clean_lines", WEAK * R)
    add("longer_hair", -WEAK * R)
    add("updo", WEAK * R)
    add("textured_top", -WEAK * R if not F else 0.0)

    add("soft_texture", WEAK * LL)
    add("layers", WEAK * LL)
    add("short_sides", -WEAK * LL)
    add("clean_lines", WEAK * LS)
    add("longer_hair", -WEAK * LS)

    add("volume_sides", WEAK * ec)

    add("asymmetry", STRONG * asym)
    add("soft_texture", WEAK * asym)
    add("textured_top", WEAK * asym)
    add("clean_lines", -WEAK * asym)

    for dim, w in ACCENT["symmetry_high"][g].items():
        add(dim, w * symh * B)

    ht = traits.get("hair_type")
    if ht == "curly":
        add("soft_texture", MEDIUM)
        add("textured_top", MEDIUM)
        add("clean_lines", -WEAK)
        add("longer_hair", -WEAK)
    elif ht == "straight":
        add("clean_lines", MEDIUM)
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
        trace["balance_factor"] = round(B, 3)

    _apply_interaction_rules(sc, L, S, N, H, R)
    if debug:
        trace["after_interactions"] = _snapshot_scores(sc)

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
            ("saturation", "after_interactions", "after_saturation"),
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


def _apply_interaction_rules(sc, L, S, N, H, R):
    m = min(L, H)
    sc["volume_sides"] += WEAK * m
    sc["curtain_fringe"] += WEAK * m
    if "textured_top" in sc and "short_sides" in sc:
        sc["textured_top"] += WEAK * m

    m = min(L, N) 
    sc["soft_texture"] += WEAK * m

    m = min(S, N) 
    sc["volume_top"] += WEAK * m
    sc["volume_sides"] -= WEAK * m

    m = min(N, R)
    sc["volume_sides"] += WEAK * m
    sc["soft_texture"] += WEAK * m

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