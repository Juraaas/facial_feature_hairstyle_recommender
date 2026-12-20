import csv
import hashlib
import os
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
import logging                                         
logging.disable(logging.INFO)

if os.name == "nt" and sys.flags.utf8_mode == 0:
    sys.exit("Uruchom w trybie UTF-8 (Windows domyślnie czyta pliki w kodowaniu cp1250):\n"
             "  $env:PYTHONUTF8 = '1' (raz na okno PowerShella)\n"
             "albo: python -X utf8 util\\baseline.py ...")

START_CWD = Path.cwd()
ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
os.environ.setdefault("LOG_LEVEL", "WARNING")
sys.path.insert(0, str(BACKEND))
os.chdir(BACKEND)

import cv2                                              
import numpy as np                                     
from src.imaging import preprocess_image                
from src.landmarks import FaceLandmarkDetector         
from src.pipeline import run_pipeline                   

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FEAT_TOL = 0.003       
COVERAGE_TOL = 0.005   
SCORE_TOL = 0.05        
TOP_TOL = 0.02    
SIG_TOL = 0.03    
GENDERS = {"man": "Man", "male": "Man", "woman": "Woman", "female": "Woman"}
_detector = None


def abspath(p) -> Path:
    """Ścieżka względem katalogu, z którego uruchomiono skrypt (przed zmianą katalogu na backend/)."""
    p = Path(p)
    return p if p.is_absolute() else (START_CWD / p).resolve()


def detector():
    global _detector
    if _detector is None:
        _detector = FaceLandmarkDetector(model_path=str(BACKEND / "models" / "face_landmarker.task"))
    return _detector


def detect_gender_safe(img):
    try:
        from src.gender import detect_gender
        g = detect_gender(img)
        return g if g in ("Man", "Woman") else None
    except Exception:
        return None


def load_image(path: Path):
    return preprocess_image(path.read_bytes())


def photo_id(path: Path) -> str:
    """Anonimowy, stabilny identyfikator z zawartości pliku (bez nazwy osoby)."""
    return "p_" + hashlib.sha1(path.read_bytes()).hexdigest()[:8]


def read_photos(photos_dir: Path):
    csv_path = photos_dir / "photos.csv"
    if not csv_path.exists():
        raise SystemExit(f"Brak {csv_path}. Zapisz opis jako zwykły plik CSV (UTF-8) z nagłówkiem: file,gender")
    files = {}
    for p in photos_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            files[p.name.lower()] = p
            files.setdefault(p.stem.lower(), p)
    photos, seen = [], set()
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = (row.get("file") or "").strip().lower()
            gender = GENDERS.get((row.get("gender") or "").strip().lower())
            if not name:
                continue
            path = files.get(name)
            if path is None:
                print(f"UWAGA: brak pliku dla wiersza '{name}' (pomijam)")
                continue
            if gender is None:
                print(f"UWAGA: nieznana płeć w wierszu '{name}' (pomijam)")
                continue
            if path in seen:
                print(f"UWAGA: duplikat wiersza '{name}' (pomijam)")
                continue
            seen.add(path)
            photos.append({"id": photo_id(path), "path": path, "gender": gender})
    return photos


def run_array(img, gender):
    """Uruchamia pipeline jak w produkcji (bez LLM). img: BGR 512x512 po preprocess_image."""
    out = {"gender": gender}
    try:
        res = run_pipeline(img, detector(), gender=gender, lang="pl", debug_rules=False, use_llm=False)
    except Exception as e:
        if os.environ.get("STYLIZZER_DEBUG"):
            import traceback
            traceback.print_exc()
        out["status"] = f"exception: {type(e).__name__}: {str(e)[:220]}"
        return out
    landmarks, features, traits, scores, recs, quality, _mask = res
    if landmarks is None:
        why = getattr(quality, "blocking_code", None) or getattr(quality, "blocking", None) or "no_face"
        out["status"] = f"blocked: {why}"
        return out
    styles = recs["all_styles"]["pl"] if isinstance(recs["all_styles"], dict) else recs["all_styles"]
    out.update({
        "status": "ok",
        "features": {k: round(float(v), 4) for k, v in features.items()},
        "traits": {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in traits.items()},
        "scores": {k: round(float(v), 3) for k, v in scores.items()},
        "top": [{"name": s["name"], "score": round(float(s["score"]), 4), "display": s.get("display_score")}
                for s in styles],
    })
    return out


def perturb(img, kind):
    if kind == "mirror":
        return cv2.flip(img, 1)
    if kind == "jpeg60":
        _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    factor = 0.85 if kind == "dark" else 1.15
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def top_names(res, n=3):
    return [s["name"] for s in res["top"][:n]]


def compare(base: dict, cur: dict):
    """Porównuje wzorzec z bieżącym wynikiem. Zwraca (problemy, uwagi)."""
    problems, notes = [], []
    for pid in sorted(set(base) | set(cur)):
        b, c = base.get(pid), cur.get(pid)
        if b is None:
            problems.append(f"{pid}: nowe zdjęcie bez wzorca (uruchom record)")
            continue
        if c is None:
            problems.append(f"{pid}: zdjęcie z wzorca nie zostało przetworzone")
            continue
        if b["status"] != c["status"]:
            problems.append(f"{pid}: status {b['status']} -> {c['status']}")
            continue
        if b["status"] != "ok":
            continue
        for k in sorted(set(b["traits"]) | set(c["traits"])):
            x, y = b["traits"].get(k), c["traits"].get(k)
            if isinstance(x, float) or isinstance(y, float):
                tol = SIG_TOL if k.startswith("sig_") else COVERAGE_TOL
                if x is None or y is None or abs(x - y) > tol:
                    problems.append(f"{pid}: cecha {k}: {x} -> {y}")
            elif x != y:
                problems.append(f"{pid}: cecha {k}: {x} -> {y}")
        for k, x in b["features"].items():
            y = c["features"].get(k)
            if y is None or abs(x - y) > FEAT_TOL:
                problems.append(f"{pid}: wartość {k}: {x} -> {y}")
        for k, x in b["scores"].items():
            y = c["scores"].get(k)
            if y is None or abs(x - y) > SCORE_TOL:
                problems.append(f"{pid}: wymiar reguł {k}: {x} -> {y}")
        if top_names(b) != top_names(c):
            problems.append(f"{pid}: top 3 {top_names(b)} -> {top_names(c)}")
        else:
            for sb, sc in zip(b["top"][:3], c["top"][:3]):
                if abs(sb["score"] - sc["score"]) > TOP_TOL:
                    notes.append(f"{pid}: wynik '{sb['name']}' {sb['score']} -> {sc['score']}")
        if b.get("gender_detected") and b["gender_detected"] != b["gender"]:
            notes.append(f"{pid}: detektor płci ({b['gender_detected']}) różni się od opisu ({b['gender']})")
    return problems, notes


def summary(results: dict):
    ok = [r for r in results.values() if r.get("status") == "ok"]
    print(f"\nPrzetworzono poprawnie: {len(ok)} z {len(results)}")
    for pid, r in results.items():
        if r.get("status") != "ok":
            print(f"  {pid}: {r.get('status')}")
    if not ok:
        return
    top1 = Counter(r["top"][0]["name"] for r in ok)
    print("Najczęstsze fryzury na 1. miejscu:", top1.most_common(5))
    sets = [set(top_names(r)) for r in ok]
    uniq = set().union(*sets)
    jac = [len(a & b) / len(a | b) for a, b in combinations(sets, 2)] or [0]
    print(f"Różnych fryzur w top 3 łącznie: {len(uniq)} | średnie podobieństwo trójek (Jaccard): {sum(jac) / len(jac):.2f}")