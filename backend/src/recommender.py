import json, re, math
from src import groq_client
from src.fade_recommender import recommend_fade_from_front
from src.logger import get_logger
from concurrent.futures import ThreadPoolExecutor

log = get_logger(__name__)

STYLE_DESCRIPTIONS = {
    "volume_top": "height on top",
    "volume_sides": "fuller sides",
    "short_sides": "shorter sides",
    "longer_hair": "longer length",
    "fringe": "front fringe",
    "clean_lines": "clean shape",
    "soft_texture": "soft texture",
    "textured_top": "textured top",
    "layers": "layered cut",
    "updo": "lifted style",
    "curtain_fringe": "curtain fringe",
    "asymmetry": "asymmetric shape",
}

STYLE_DESCRIPTIONS_PL = {
    "volume_top": "objętość na górze",
    "volume_sides": "pełniejsze boki",
    "short_sides": "krótkie boki",
    "longer_hair": "dłuższe włosy",
    "fringe": "grzywka",
    "clean_lines": "czysty kształt",
    "soft_texture": "miękka tekstura",
    "textured_top": "góra z teksturą",
    "layers": "warstwowe cięcie",
    "updo": "upięcie",
    "curtain_fringe": "kurtynowa grzywka",
    "asymmetry": "asymetryczny kształt",
}

STYLE_REASONS = {
    "volume_top": "Makes good use of height on top.",
    "volume_sides": "Makes good use of fuller sides.",
    "short_sides": "Makes good use of shorter sides.",
    "longer_hair": "Makes good use of longer hair.",
    "fringe": "Makes good use of a fringe.",
    "clean_lines": "Makes good use of clean, defined lines.",
    "soft_texture": "Makes good use of soft texture.",
    "textured_top": "Makes good use of texture on top.",
    "layers": "Makes good use of layered cutting.",
    "updo": "Makes good use of a lifted style.",
    "curtain_fringe": "Makes good use of a curtain fringe.",
    "asymmetry": "Makes good use of an asymmetric shape.",
}

STYLE_REASONS_PL = {
    "volume_top": "Dobrze wykorzystuje objętość na górze.",
    "volume_sides": "Dobrze wykorzystuje objętość po bokach.",
    "short_sides": "Dobrze wykorzystuje krótsze boki.",
    "longer_hair": "Dobrze wykorzystuje dłuższą długość włosów.",
    "fringe": "Dobrze wykorzystuje grzywkę.",
    "clean_lines": "Dobrze wykorzystuje wyraźne, czyste linie.",
    "soft_texture": "Dobrze wykorzystuje miękką teksturę.",
    "textured_top": "Dobrze wykorzystuje teksturę na górze.",
    "layers": "Dobrze wykorzystuje warstwowe cięcie.",
    "updo": "Dobrze wykorzystuje uniesione upięcie.",
    "curtain_fringe": "Dobrze wykorzystuje kurtynową grzywkę.",
    "asymmetry": "Dobrze wykorzystuje asymetryczny kształt.",
}

REDUNDANT_FEATURE_GROUPS = [
    {"fringe", "curtain_fringe"},
]

NEGATIVE_EXPLANATIONS = {
    "fringe": "fringe may not suit your eye proportions or add unwanted weight to the forehead",
    "volume_sides": "side volume may widen your face shape",
    "volume_top": "extra height may emphasise the length of your face",
    "short_sides": "very short sides may emphasise the width of your jaw",
    "clean_lines": "sharp geometric cuts can highlight facial asymmetry",
    "soft_texture": "heavy texture may work against your face's natural structure",
    "longer_hair": "added length risks elongating your face further",
    "textured_top": "textured volume on top may unbalance a prominent chin",
    "layers": "heavy layering may not suit your face proportions",
    "updo": "lifted styles may elongate your face further",
    "curtain_fringe": "a centre parting may emphasise close-set eyes",
    "asymmetry": "an off-centre shape may hide your naturally symmetrical features",
}

NEGATIVE_EXPLANATIONS_PL = {
    "fringe": "grzywka może zasłaniać oczy lub dodawać wagi czołu",
    "volume_sides": "objętość boków może optycznie poszerzyć twarz",
    "volume_top": "dodatkowa wysokość może podkreślić długość twarzy",
    "short_sides": "bardzo krótkie boki mogą mocniej podkreślać szerokość szczęki",
    "clean_lines": "geometryczne cięcia mogą uwydatniać asymetrię",
    "soft_texture": "miękka tekstura może nie pasować do struktury twarzy",
    "longer_hair": "długość może dodatkowo wydłużyć twarz",
    "textured_top": "teksturowana góra może zaburzyć balans przy wyraźnej brodzie",
    "layers": "warstwy mogą nie pasować do proporcji twarzy",
    "updo": "upięcie może wydłużyć twarz",
    "curtain_fringe": "środkowy przedziałek może uwydatnić blisko osadzone oczy",
    "asymmetry": "asymetryczny kształt może przesłonić naturalną symetrię Twojej twarzy",
}

TRAIT_EXPLANATIONS = {
    "face_length": {
        "long": "long face shape — styles with side volume and fringe work in your favour",
        "short": "shorter face shape — height on top helps elongate proportions",
        "balanced": "face length is well balanced",
    },
    "forehead": {
        "high": "high forehead — fringe optically lowers the hairline",
        "low": "low forehead — keep the forehead open, avoid heavy fringe",
    },
    "jaw": {
        "wide": "wide jaw — soft layered styles reduce visual sharpness",
        "narrow": "narrow jaw — side volume improves overall balance",
    },
    "eyes": {
        "wide": "wide-set eyes — vertical emphasis and clean partings suit you well",
        "close": "close-set eyes — side width creates better visual spacing",
    },
    "lips": {
        "wide": "wider lips — soft texture on top balances the lower face",
        "narrow": "narrower lips — clean structured styles complement well",
    },
    "chin": {
        "prominent": "prominent chin — textured top and length balance the profile",
        "recessed": "recessed chin — volume on top draws focus upward",
    },
    "symmetry": {
        "high": "high facial symmetry — clean geometric styles suit you well",
        "low": "noticeable asymmetry — textured styles redistribute visual balance",
    },
    "thirds_vertical": {
        "top_heavy": "forehead dominates — fringe and side volume balance the face",
        "bottom_heavy": "lower face dominates — height on top corrects the balance",
    },
    "hair_type": {
    "curly": "your natural texture can work well with styles that embrace movement and volume",
    "coily": "your natural texture can work well with rounded shape, controlled volume, and defined texture",
    "straight": "clean and structured styles tend to complement your natural texture",
    "wavy": "soft textured styles can enhance your natural movement",
    },
    "hairline": {
        "receding": "your hairline shape may work better with styles that avoid heavy forward fringe",
        "uneven": "your hairline shape may benefit from softer texture and less rigid outlines",
    },
}

TRAIT_EXPLANATIONS_PL = {
    "face_length": {
        "long": "wydłużony kształt twarzy - objętość po bokach i grzywka pomagają zrównoważyć proporcje",
        "short": "krótszy kształt twarzy - wysokość na górze pomaga optycznie wydłużyć proporcje",
        "balanced": "długość twarzy jest dobrze zbalansowana",
    },

    "forehead": {
        "high": "wysokie czoło - grzywka pomaga optycznie obniżyć linię włosów",
        "low": "niskie czoło - warto pozostawić czoło bardziej odkryte i unikać ciężkiej grzywki",
    },

    "jaw": {
        "wide": "szeroka szczęka - miękkie, warstwowe fryzury pomagają złagodzić jej optyczną szerokość",
        "narrow": "wąska szczęka - objętość po bokach pomaga poprawić proporcje twarzy",
    },

    "eyes": {
        "wide": "szeroko rozstawione oczy - pionowe akcenty i uporządkowane przedziałki dobrze równoważą proporcje",
        "close": "oczy blisko siebie - objętość po bokach pomaga stworzyć wrażenie większego odstępu",
    },

    "lips": {
        "wide": "szersze usta - lekka tekstura na górze pomaga zrównoważyć dolną część twarzy",
        "narrow": "węższe usta - uporządkowane i strukturalne fryzury dobrze uzupełniają proporcje",
    },

    "chin": {
        "prominent": "wyraźny podbródek - tekstura na górze i odpowiednia długość pomagają zrównoważyć profil",
        "recessed": "cofnięty podbródek - objętość na górze pomaga skierować uwagę wyżej",
    },

    "symmetry": {
        "high": "wysoka symetria twarzy - uporządkowane, geometryczne fryzury dobrze współgrają z proporcjami",
        "low": "zauważalna asymetria - teksturowane fryzury pomagają rozłożyć uwagę i zrównoważyć twarz",
    },

    "thirds_vertical": {
        "top_heavy": "górna część twarzy dominuje - grzywka i objętość po bokach pomagają zrównoważyć proporcje",
        "bottom_heavy": "dolna część twarzy dominuje - wysokość na górze pomaga poprawić balans",
    },

    "hair_type": {
        "curly": "naturalne loki dobrze współgrają z fryzurami wykorzystującymi ruch i objętość",
        "coily": "naturalna struktura dobrze współgra z zaokrąglonym kształtem, kontrolowaną objętością i wyraźną teksturą",
        "straight": "proste włosy dobrze współgrają z uporządkowanymi i strukturalnymi fryzurami",
        "wavy": "delikatnie teksturowane fryzury mogą podkreślić naturalny ruch falowanych włosów",
    },

    "hairline": {
        "receding": "cofająca się linia włosów - lepiej sprawdzą się fryzury unikające ciężkiej grzywki zaczesanej do przodu",
        "uneven": "nierówna linia włosów - dobrze zadziała lekka tekstura",
    },
}


def load_hairstyles(path="data/hairstyles.json"):
    with open(path, "r") as f:
        return json.load(f)["styles"]


def compute_traits_influences(traits, gender):
    from src.rules import apply_rules
    base_scores = apply_rules(traits, gender=gender)
    influences = {}

    for key in traits:
        if key.startswith("sig_"):
            continue                                   
        if traits[key] in {None, "normal", "balanced", "slight_imbalance"}:
            continue
        traits_without = {**traits, key: "normal"}
        if f"sig_{key}" in traits_without:
            traits_without[f"sig_{key}"] = 0.0 
        if key == "symmetry" and "sig_sym_high" in traits_without:
            traits_without["sig_sym_high"] = 0.0
        scores_without = apply_rules(traits_without, gender=gender)
        delta = {
            dim: round(base_scores.get(dim, 0) - scores_without.get(dim, 0), 3)
            for dim in base_scores
            if abs(base_scores.get(dim, 0) - scores_without.get(dim, 0)) > 0.01
        }
        total_impact = sum(abs(v) for v in delta.values())
        if total_impact > 0.5:
            influences[key] = {
                "value": traits[key],
                "total_impact": round(total_impact, 3),
                "delta": delta,
            }
    return dict(sorted(
        influences.items(),
        key=lambda x: x[1]["total_impact"],
        reverse=True,
    ))


_BALANCE_CACHE = {}

def load_balance(path="data/style_balance.json"):
    if path not in _BALANCE_CACHE:
        try:
            with open(path, "r", encoding="utf-8") as f:
                _BALANCE_CACHE[path] = json.load(f)
        except (OSError, ValueError):
            _BALANCE_CACHE[path] = None
    return _BALANCE_CACHE[path]


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def rank_with_balance(styles, raw_scores, user_scores, gender, top_k, balance):
    n = len(styles)
    cfg = (balance or {}).get(gender)
    if not cfg:
        return sorted(range(n), key=lambda i: raw_scores[i], reverse=True)

    strength = sum(abs(v) for v in user_scores.values())
    weak = min(1.0, max(0.0, 1.0 - strength / (cfg.get("need_scale") or 1.0)))
    bias = cfg.get("bias", {})
    base = [raw_scores[i] + cfg.get("prior_lambda", 0.0) * weak * float(styles[i].get("versatility", 0.5)) for i in range(n)]
    ordered = sorted(base)
    median = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    threshold = median + cfg.get("floor", 0.5) * (max(base) - median)
    eligible = [i for i in range(n) if base[i] >= threshold]
    final = [base[i] + bias.get(styles[i]["name"], 0.0) for i in range(n)]

    by_final = sorted(eligible, key=lambda i: final[i], reverse=True)
    rest = sorted((i for i in range(n) if i not in eligible), key=lambda i: base[i], reverse=True)
    lam = cfg.get("mmr_lambda", 0.0)
    if lam <= 0 or top_k < 2 or len(by_final) < 2:
        return by_final + rest

    dims = sorted({d for s in styles for d in s["attributes"]})
    vecs = [[s["attributes"].get(d, 0.0) for d in dims] for s in styles]
    lo, hi = min(final[i] for i in eligible), max(final[i] for i in eligible)
    span = (hi - lo) or 1.0
    chosen = [by_final[0]]
    while len(chosen) < min(top_k, len(by_final)):
        best, best_val = None, None
        for i in by_final:
            if i in chosen:
                continue
            val = (final[i] - lo) / span - lam * max(_cosine(vecs[i], vecs[c]) for c in chosen)
            if best_val is None or val > best_val:
                best, best_val = i, val
        chosen.append(best)
    return chosen + [i for i in by_final if i not in chosen] + rest


def score_hairstyle(user_scores, style):
    score = 0.0
    total_importance = 0.0

    for key, user_value in user_scores.items():
        style_value = style["attributes"].get(key, 0)
        
        importance = abs(user_value)
        total_importance += importance

        score += user_value * style_value
    
    if total_importance == 0:
        return 0.0
    
    final_score = score / total_importance

    return final_score


def _deduplicate_contributions(contributions):
    result = []
    used_groups = set()

    for contribution in contributions:
        feature = contribution["feature"]

        group_index = None

        for i, group in enumerate(REDUNDANT_FEATURE_GROUPS):
            if feature in group:
                group_index = i
                break

        if group_index is None:
            result.append(contribution)
            continue

        if group_index in used_groups:
            continue

        group_features = REDUNDANT_FEATURE_GROUPS[group_index]

        candidates = [
            c for c in contributions
            if c["feature"] in group_features
        ]

        strongest = max(
            candidates,
            key=lambda c: abs(c["raw"])
        )

        result.append(strongest)
        used_groups.add(group_index)

    return result


def explain_match(user_scores, style, total_score, lang="pl"):
    descriptions = STYLE_DESCRIPTIONS_PL if lang == "pl" else STYLE_DESCRIPTIONS
    reasons = STYLE_REASONS_PL if lang == "pl" else STYLE_REASONS
    negatives_map = NEGATIVE_EXPLANATIONS_PL if lang == "pl" else NEGATIVE_EXPLANATIONS
    positive = []
    negative = []

    pos_total = 0.0
    neg_total = 0.0

    attributes = style.get("attributes", {})

    for key, user_value in user_scores.items():
        if user_value == 0:
            continue

        style_value = attributes.get(key, 0)
        contribution = user_value * style_value

        if contribution > 0:
            positive.append({
                "feature": key,
                "raw": contribution,
                "desc": descriptions.get(key,key),
                "reason": reasons.get(key, ""),
            })
            pos_total += contribution
        
        elif contribution < 0:
            negative.append({
                "feature": key,
                "raw": contribution,
                "desc": descriptions.get(key, key),
                "reason": negatives_map.get(
                    key, 
                    "może nie pasować do profilu Twojej twarzy" if lang == "pl"
                    else "may not suit your face profile"
            ),
            })
            neg_total += abs(contribution)

    positive = _deduplicate_contributions(positive)
        
    for c in positive:
        c["percent"] = c["raw"] / pos_total if pos_total > 0 else 0.0
    
    for c in negative:
        c["percent"] = abs(c["raw"]) / neg_total if neg_total > 0 else 0.0

    positive.sort(key=lambda x: x["percent"], reverse=True)
    negative.sort(key=lambda x: x["percent"], reverse=True)

    return positive, negative


def _build_face_analysis(influences, traits, lang="pl"):
    explanations = []
    skip_values  = { None, "normal", "balanced", "slight_imbalance"}
    seen_dims = set()

    priority_order = ["hairline", "hair_type"] + [
        k for k in influences.keys() if k not in ("hairline", "hair_type")
    ]

    for key in priority_order:
        if key not in influences:
            continue
        info = influences[key]      
        value = info["value"]
        if value in skip_values:
            continue

        exp = TRAIT_EXPLANATIONS.get(key, {}).get(value)
        if not exp:
            continue
        delta = info["delta"]
        top_dims = sorted(delta.items(), key=lambda x: abs(x[1]), reverse=True)[:2]
        filtered_dims = [(d, c) for d, c in top_dims if d not in seen_dims]

        if not filtered_dims and top_dims:
            continue

        dim_hints = []
        for dim, change in top_dims:
            desc = STYLE_DESCRIPTIONS.get(dim, dim)
            dim_hints.append(f"favours {desc}" if change > 0 else f"works against {desc}")
            seen_dims.add(dim)
        if dim_hints:
            exp = f"{exp} ({', '.join(dim_hints)})"
        explanations.append(exp)
        
        if len(explanations) >= 5:
            break
        
    return explanations


def _build_face_analysis_llm(user_scores, influences, traits, gender="Man", lang="pl"):
    client = groq_client.get_client()
    if client is None:
        return _build_face_analysis(influences, traits)
    if not groq_client.available():
        log.info("GROQ_SKIPPED where=face_analysis lang=%s (pause after rate limit)", lang)
        return _build_face_analysis(influences, traits)

    trait_summary = _prepare_trait_summary(user_scores, lang=lang)

    if not trait_summary:
        if lang == "pl":
            return [
                "Proporcje Twojej twarzy są dobrze zbalansowane.",
                "Większość fryzur powinna dobrze współgrać z Twoimi proporcjami."
            ]
        return [
            "Your facial proportions are well balanced.",
            "Most hairstyles should work well with your proportions."
        ]

    gender_pl = "Kobieta" if gender == "Woman" else "Mężczyzna"
    gender_en = "Female" if gender == "Woman" else "Male"

    if lang == "pl":
        system_msg = (
            "Jesteś doświadczonym fryzjerem. "
            "Piszesz krótką, praktyczną analizę doboru fryzury dla klienta.\n"

            "Zwracaj się bezpośrednio: "
            "'Twoja twarz', 'dla Ciebie', 'u Ciebie'.\n"

            "Nigdy nie używaj: "
            "'jego', 'jej', 'klient', 'osoba'.\n"

            "Otrzymujesz wyliczony profil idealnych cech fryzury. "
            "Nie zmieniaj jego priorytetów i nie wymyślaj nowych cech.\n"

            "Najpierw kieruj rekomendacje według SIŁY sygnału. "
            "Najsilniejsze cechy są najważniejsze. "
            "Słabsze cechy mogą być użyte tylko jako uzupełnienie, "
            "nigdy jako główna rada, jeśli istnieją silniejsze sygnały.\n"

            "Nie musisz wymieniać każdej cechy. "
            "Skup się na 2-3 najważniejszych wskazówkach.\n"

            "Każde zdanie musi mówić konkretnie CO wybrać lub CZEGO UNIKAĆ "
            "i krótko wyjaśniać DLACZEGO.\n"

            "Nie opisuj ponownie cech twarzy. "
            "Nie używaj języka diagnostycznego ani technicznych nazw parametrów.\n"

            "Odpowiadasz TYLKO w JSON: "
            '{"sentences": ["...", "...", "..."]}'
        )
        user_msg = (
            f"Klient ({gender_pl}). "
            "Poniżej znajduje się wyliczony profil idealnych cech fryzury:\n\n"
            + "\n".join(trait_summary)
            + "\n\n"
            "Napisz dokładnie 3 krótkie zdania.\n"
            "Każde zdanie ma być jedną konkretną poradą stylistyczną.\n"
            "Priorytet nadaj najsilniejszym sygnałom z profilu.\n"
            "Nie dodawaj cech, których nie ma w profilu.\n"
            "Nie przedstawiaj słabszej cechy jako głównego zalecenia, "
            "jeśli istnieje silniejszy sygnał.\n"
            "Połącz rekomendację z krótkim uzasadnieniem.\n\n"
            '{"sentences": ["rada 1", "rada 2", "rada 3"]}'
        )
    else:
        system_msg = (
            "You are an experienced hairstylist writing a short, practical hairstyle "
            "recommendation for a client.\n"
            "Address the client directly using: \"your face\", \"for you\", \"your jawline\".\n"
            "Never use: \"his\", \"her\", \"the client\", \"this person\".\n\n"

            "The input is an already-calculated ideal hairstyle profile derived from "
            "the client's facial features. You must NOT recalculate the profile, change "
            "the priorities, or invent additional hairstyle features.\n"
            "Positive values indicate hairstyle features that should be used.\n"
            "Negative values indicate hairstyle features that should be avoided.\n"
            "The larger the absolute value, the more important the feature is.\n\n"

            "Prioritize the strongest signals. Focus mainly on the 2–3 most important "
            "features and use weaker signals only as supporting advice.\n"
            "Do not give equal attention to every feature.\n"
            "Do not mention facial measurements, technical parameter names, scores, "
            "or the internal recommendation system.\n"
            "Do not simply describe the client's facial characteristics.\n\n"

            "Each sentence must tell the client what hairstyle characteristic to choose "
            "or avoid and briefly explain why it is beneficial or problematic.\n"
            "Write exactly 3 short, practical sentences.\n\n"

            "Reply ONLY in valid JSON format:\n"
            "{\"sentences\": [\"advice 1\", \"advice 2\", \"advice 3\"]}"
        )
        user_msg = (
            f"({gender_en}) client. "
            "The following is the calculated ideal hairstyle profile:\n\n"
            + "\n".join(trait_summary)
            + "\n\n"
            "Based ONLY on this profile, write exactly 3 short hairstyle recommendations.\n"
            "Prioritize the strongest positive and negative signals.\n"
            "Tell the client what to choose or avoid and why.\n"
            "Do not introduce any hairstyle features that are not present in the profile.\n"
            "Do not repeat facial characteristics or technical feature names.\n"
            "Each sentence should communicate one clear, practical styling recommendation.\n\n"
            "{\"sentences\": [\"advice 1\", \"advice 2\", \"advice 3\"]}"
        )

    try:
        response = client.chat.completions.create(
            model = "qwen/qwen3.8-27b",
            max_tokens = 400,
            temperature = 0.7,
            top_p = 0.80,
            reasoning_effort="none",
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        )

        text = response.choices[0].message.content.strip()
        if not text.endswith('}'):
            matches = re.findall(r'"([^"]*)"', text)
            if matches:
                sentences = [m for m in matches if len(m) > 10]
                if sentences:
                    return sentences[:3]
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            for suffix in [']}', '}', ']']:
                try:
                    parsed = json.loads(text + suffix)
                    break
                except json.JSONDecodeError:
                    continue
            else:
                log.warning("LLM JSON parse failed: %r", text)
                return _build_face_analysis(influences, traits)

        if isinstance(parsed, dict) and "sentences" in parsed:
            sentences = parsed["sentences"]
        elif isinstance(parsed, list):
            sentences = parsed
        else:
            log.warning("LLM unexpected structure: %r", parsed)
            return _build_face_analysis(influences, traits)

        if isinstance(sentences, list) and all(isinstance(s, str) for s in sentences):
            return sentences[:3]

    except Exception as e:
        groq_client.handle_error(e, "face_analysis")

    return _build_face_analysis(influences, traits)


def _prepare_trait_summary(user_scores, lang="pl"):
    descriptions = (
        STYLE_DESCRIPTIONS_PL
        if lang == "pl"
        else STYLE_DESCRIPTIONS
    )

    if not user_scores:
        return []

    positive = []
    negative = []

    for dim, value in user_scores.items():
        if abs(value) < 0.01:
            continue

        desc = descriptions.get(dim, dim)

        if value > 0:
            positive.append((dim, value, desc))
        else:
            negative.append((dim, value, desc))

    positive.sort(key=lambda x: x[1], reverse=True)
    negative.sort(key=lambda x: abs(x[1]), reverse=True)

    positive = positive[:3]
    negative = negative[:2]
    summary = []

    if lang == "pl":
        if positive:
            summary.append("NAJWAŻNIEJSZE CECHY FRYZURY, KTÓRE WARTO WYKORZYSTAĆ:")
            for dim, value, desc in positive:
                summary.append(f"- {desc} (siła: {value:+.1f})")

        if negative:
            summary.append("NAJWAŻNIEJSZE CECHY FRYZURY, KTÓRYCH WARTO UNIKAĆ:")
            for dim, value, desc in negative:
                summary.append(f"- {desc} (siła: {abs(value):.1f})")

    else:
        if positive:
            summary.append("MOST IMPORTANT HAIRSTYLE FEATURES TO EMPHASIZE:")
            for dim, value, desc in positive:
                summary.append(f"- {desc} (strength: {value:+.1f})")

        if negative:
            summary.append("MOST IMPORTANT HAIRSTYLE FEATURES TO AVOID:")
            for dim, value, desc in negative:
                summary.append(f"- {desc} (strength: {abs(value):.1f})")

    return summary


def _build_style_result(style, user_scores, traits, score, lang):
    positive, negative = explain_match(
        user_scores,
        style,
        score,
        lang=lang
    )
    display_score = calculate_display_score(user_scores, style)

    return {
        "name": style["name"],
        "score": score,
        "display_score": display_score,
        "category": style.get("category", ""),
        "tags": style.get(f"tags_{lang}", style.get("tags", [])),
        "description": style.get(
            f"description_{lang}",
            style.get("description", "")
        ),
        "contributions": positive,
        "negatives": negative,
        "image": style.get("image"),
    }


def calculate_display_score(user_scores, style):
    attributes = style.get("attributes", {})

    total_importance = 0.0
    total_match = 0.0

    for key, user_value in user_scores.items():
        importance = abs(user_value)

        if importance < 0.01:
            continue

        style_value = attributes.get(key, 0.0)

        if user_value > 0:
            target = 1.0
        else:
            target = 0.0

        closeness = 1.0 - abs(style_value - target)

        total_match += importance * closeness
        total_importance += importance

    if total_importance == 0:
        return 50

    return round(
        100 * total_match / total_importance
    )


def generate_recommendations(user_scores, traits, gender="Man", top_k=3, 
                             hairstyles_path="data/hairstyles.json", lang="pl", use_llm=True,
                             balance_path="data/style_balance.json"):
    styles = load_hairstyles(hairstyles_path)
    influences = compute_traits_influences(traits, gender)
    fade_rec = recommend_fade_from_front(traits, gender)
    log.debug("influences: %s", list(influences.keys()))
    raw_scores = [score_hairstyle(user_scores, style) for style in styles]
    order = rank_with_balance(styles, raw_scores, user_scores, gender, top_k, load_balance(balance_path))
    head = sorted(order[:top_k], key=lambda i: calculate_display_score(user_scores, styles[i]), reverse=True)
    order = head + order[top_k:]
    results_pl = [_build_style_result(styles[i], user_scores, traits, raw_scores[i], lang="pl") for i in order]
    results_en = [_build_style_result(styles[i], user_scores, traits, raw_scores[i], lang="en") for i in order]

    results_pl.sort(key=lambda x: x["score"], reverse=True)
    results_en.sort(key=lambda x: x["score"], reverse=True)

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_pl = ex.submit(_build_face_analysis_llm, user_scores, influences, traits, gender, "pl")
        f_en = ex.submit(_build_face_analysis_llm, user_scores, influences, traits, gender, "en")
        if use_llm:
            face_analysis = {"pl": f_pl.result(), "en": f_en.result()}
        else:
            face_analysis = {"pl": [], "en": []}

    return {
        "top_styles": {
            "pl": results_pl[:top_k],
            "en": results_en[:top_k],
        },
        "all_styles": {
            "pl": results_pl,
            "en": results_en,
        },
        "face_analysis": face_analysis,        
        "trait_influences": influences,
        "fade_recommendation": fade_rec,
    }