"""
  python util/compute_norms.py <folder ze zdjęciami> --tag v5 [--target 800] [--device cpu|cuda] [--min-age 20]
                               [--gender-source detector|utk] [--seed 7] [--trim 4.0] [--stats-only]
"""
import argparse
import csv
import hashlib
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import regression_lib as lib
from src import hair_segmentation as hs
from src.features import extract_features
from src.geometry import FaceGeometry
from src.quality import assess_quality
from src.validation import validate_features, validate_landmarks

try:
    from src.pipeline import HAIRLINE_RATIO_MAX, HAIRLINE_RATIO_MIN
except ImportError:
    HAIRLINE_RATIO_MIN, HAIRLINE_RATIO_MAX = 0.85, 2.0

RAW_DIR = lib.ROOT / "audit_out"
NORMS_DIR = lib.BACKEND / "data" / "norms"
PREFIX = {"Man": "male", "Woman": "female"}
COMPARE = ["face_ratio", "core_ratio", "upper_third", "middle_third", "lower_third", "jaw_ratio", "eye_ratio",
           "lip_ratio", "nose_position", "lower_face_ratio", "chin_prominence", "symmetry"]


def trim_outliers(df, z=4.0):
    """Odrzuca wiersze, w których jakakolwiek cecha odbiega o więcej niż z odchyleń od mediany (odporne MAD)."""
    keep = pd.Series(True, index=df.index)
    for col in df.columns:
        med = df[col].median()
        mad = (df[col] - med).abs().median() * 1.4826
        if mad > 0:
            keep &= ((df[col] - med).abs() <= z * mad)
    return df[keep], int((~keep).sum())


def make_stats(df):
    """Format dotychczasowych plików norm: wiersze mean, std, p5, p25, p75, p95; kolumny to cechy."""
    return pd.DataFrame({
        "mean": df.mean(), "std": df.std(),
        "p5": df.quantile(0.05), "p25": df.quantile(0.25),
        "p75": df.quantile(0.75), "p95": df.quantile(0.95),
    }).T


def make_extra(df):
    """Dodatkowe percentyle do kalibracji progów (osobny plik, żeby nie zmieniać formatu norm)."""
    return pd.DataFrame({
        "n": df.count(), "p10": df.quantile(0.10), "p50": df.quantile(0.50), "p90": df.quantile(0.90),
    }).T


def make_segmenter(device):
    if device == "cpu":
        return hs.segment_face
    import torch
    processor, model = hs.load_segmentation_model()
    model.to(device).eval()

    def segment(img_bgr):
        h, w = img_bgr.shape[:2]
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
        up = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        seg_map = up.argmax(dim=1).squeeze().cpu().numpy()
        return ((seg_map == hs.HAIR_CLASS).astype(np.uint8) * 255,
                (seg_map == hs.SKIN_CLASS).astype(np.uint8) * 255)

    return segment


def file_id(path, folder):
    return hashlib.sha1(str(path.relative_to(folder)).encode("utf-8")).hexdigest()[:12]


def gender_and_age(img):
    """Płeć i szacowany wiek z InsightFace (buffalo_l), z marginesem wokół zdjęcia jak w produkcyjnym detect_gender."""
    try:
        from src.gender import get_app
        pad = int(0.30 * min(img.shape[:2]))
        padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(127, 127, 127))
        faces = get_app().get(padded)
        if not faces:
            return None, None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        sex = getattr(face, "sex", None)
        if sex is not None:
            gender = "Woman" if sex == "F" else "Man"
        else:
            gender = "Woman" if int(face.gender) == 0 else "Man"
        age = getattr(face, "age", None)
        return gender, (int(age) if age is not None else None)
    except Exception:
        return None, None


def analyse(path, detector, segment, a):
    """Ten sam przebieg co run_pipeline, ale tylko do cech. Zwraca (status, płeć, cechy)."""
    img = lib.load_image(path)
    if img is None:
        return "unreadable", None, None
    lm = detector.detect(img)
    if lm is None or not validate_landmarks(lm).valid:
        return "no_face", None, None
    q = assess_quality(lm, img)
    if q.blocking:
        return "quality: " + str(q.blocking)[:48], None, None

    if a.gender_source == "utk":                    # UTKFace: wiek_płeć_rasa_data.jpg (0 = mężczyzna, 1 = kobieta)
        parts = path.name.split("_")
        gender = {"0": "Man", "1": "Woman"}.get(parts[1]) if len(parts) >= 2 else None
        age = int(parts[0]) if parts and parts[0].isdigit() else None
    else:
        gender, age = gender_and_age(img)
    if gender is None:
        return "gender_unknown", None, None
    if age is not None and age < a.min_age:
        return "age_below_min", gender, None

    hair, skin = segment(img)
    if hair is None or skin is None:
        return "segmentation_failed", gender, None
    geo = FaceGeometry(lm)
    fw = geo.face_width()
    brow = float(geo.brow_line_y())
    cx = float((lm[234][0] + lm[454][0]) / 2)
    y = hs.find_hairline_y(hair, fw, skin_mask=skin, brow_y=brow, center_x=cx)
    if y is None:
        return "no_reliable_hairline", gender, None
    ratio = (float(geo.chin()[1]) - float(y)) / fw
    if not (HAIRLINE_RATIO_MIN <= ratio <= HAIRLINE_RATIO_MAX):
        return "hairline_implausible", gender, None
    feats = extract_features(lm, hairline_y=y)
    if not validate_features(feats).valid:
        return "features_invalid", gender, None
    out = {k: float(v) for k, v in feats.items()}
    out["_forehead_visible"] = (brow - float(y)) / fw      # diagnostyka (poza normami): ile czoła widać
    return "ok", gender, out


def preflight(device):
    """Sprawdza środowisko, zanim ruszy długi przebieg (najczęstszy kłopot: niezgodne wersje torch i torchvision)."""
    try:
        import torch
        import torchvision
        print(f"torch {torch.__version__} | torchvision {torchvision.__version__} | CUDA dostępna: {torch.cuda.is_available()}")
        if device == "cuda" and not torch.cuda.is_available():
            sys.exit("Wybrano --device cuda, ale CUDA jest niedostępna (zainstalowany torch może być wersją CPU). "
                     "Użyj --device cpu albo zainstaluj torch w wersji z obsługą GPU.")
        hs.load_segmentation_model()
    except Exception as e:
        sys.exit(f"Środowisko nie jest gotowe do segmentacji włosów: {type(e).__name__}: {e}\n"
                 "Najczęstsza przyczyna to niezgodne wersje torch i torchvision: zainstaluj obie z tego samego źródła "
                 "(to samo CPU albo ta sama wersja CUDA).")


def collect(a, raw_path, seen_path):
    folder = lib.abspath(a.folder)
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in lib.IMG_EXT)
    random.Random(a.seed).shuffle(files)
    print(f"Znaleziono {len(files)} zdjęć w {folder}")

    seen, counts = {}, Counter()
    if seen_path.exists():
        with open(seen_path, encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                if len(row) >= 3:
                    seen[row[0]] = row[1]
                    if row[1] == "ok":
                        counts[row[2]] += 1
        print(f"Wznawiam: już przetworzono {len(seen)} zdjęć, zaakceptowano {dict(counts)}")

    cols = pd.read_csv(raw_path, nrows=0).columns.tolist() if raw_path.exists() else None
    preflight(a.device)
    detector = lib.detector()
    segment = make_segmenter(a.device)
    raw_f = open(raw_path, "a", encoding="utf-8", newline="")
    seen_f = open(seen_path, "a", encoding="utf-8", newline="")
    seen_w = csv.writer(seen_f)
    raw_w = csv.DictWriter(raw_f, fieldnames=cols) if cols else None
    t0, processed, env_fail = time.time(), 0, 0
    try:
        for p in files:
            if counts["Man"] >= a.target and counts["Woman"] >= a.target:
                break
            fid = file_id(p, folder)
            if fid in seen:
                continue
            try:
                status, gender, feats = analyse(p, detector, segment, a)
            except Exception as e:
                status, gender, feats = f"error: {type(e).__name__}", None, None
            if status == "segmentation_failed" or status.startswith("error:"):
                env_fail += 1                           # błąd środowiska: nie zapisujemy zdjęcia jako przetworzonego
                if env_fail >= 5:
                    sys.exit(f"5 błędów z rzędu ({status}). Sprawdź instalację torch i torchvision oraz komunikaty powyżej. "
                             "Zebrane dotąd dane zostały zachowane, po naprawie uruchom to samo polecenie.")
                continue
            env_fail = 0
            if status == "ok" and counts[gender] >= a.target:
                status = "skipped_full"                 # ta płeć jest już zebrana
            seen[fid] = status
            seen_w.writerow([fid, status, gender or ""])
            seen_f.flush()
            processed += 1
            if status == "ok":
                if raw_w is None:
                    cols = ["file_id", "gender"] + list(feats.keys())
                    raw_w = csv.DictWriter(raw_f, fieldnames=cols)
                    if raw_f.tell() == 0:
                        raw_w.writeheader()
                raw_w.writerow({"file_id": fid, "gender": gender, **feats})
                raw_f.flush()
                counts[gender] += 1
            if processed % 50 == 0:
                rate = (time.time() - t0) / processed
                bad = Counter(v for v in seen.values() if v not in ("ok", "skipped_full"))
                print(f"  przetworzono {processed} w tej sesji ({rate:.1f} s/zdjęcie) | zaakceptowano {dict(counts)} | "
                      f"najczęstsze odrzucenia: {bad.most_common(2)}")
    finally:
        raw_f.close()
        seen_f.close()


def finalize(a, raw_path, seen_path):
    if not raw_path.exists():
        sys.exit("Brak surowych cech. Uruchom bez --stats-only.")
    df = pd.read_csv(raw_path)
    NORMS_DIR.mkdir(parents=True, exist_ok=True)

    if seen_path.exists():
        statuses = Counter()
        with open(seen_path, encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                if len(row) >= 2:
                    statuses[row[1]] += 1
        total = sum(statuses.values())
        print(f"\n=== wynik bramki i selekcji (łącznie {total} zdjęć) ===")
        for k, v in statuses.most_common():
            print(f"  {k:48s} {v:6d}  {100 * v / total:5.1f}%")

    for gender, prefix in PREFIX.items():
        g_all = df[df["gender"] == gender].drop(columns=["file_id", "gender"])
        diag = [c for c in g_all.columns if c.startswith("_")]
        g = g_all.drop(columns=diag)
        if len(g) < 30:
            print(f"\n{gender}: tylko {len(g)} twarzy, pomijam (za mało)")
            continue
        trimmed, removed = trim_outliers(g, a.trim)
        stats, extra = make_stats(trimmed), make_extra(trimmed)
        stats.to_csv(NORMS_DIR / f"{prefix}_norms_{a.tag}.csv")
        extra.to_csv(NORMS_DIR / f"{prefix}_norms_{a.tag}_extra.csv")
        print(f"\n=== {gender}: {len(g)} twarzy, po odrzuceniu skrajnych {len(trimmed)} (usunięto {removed}) ===")
        print(stats.round(3).to_string())
        for old_tag in ("v4", "v3"):
            old_path = NORMS_DIR / f"{prefix}_norms_{old_tag}.csv"
            if old_path.exists() and a.tag != old_tag:
                old = pd.read_csv(old_path, index_col=0)
                print(f"\n--- porównanie z normami {old_tag} (stare -> nowe) ---")
                for c in COMPARE:
                    if c in old.columns and c in stats.columns:
                        print(f"  {c:18s} średnia {old.loc['mean', c]:.3f} -> {stats.loc['mean', c]:.3f} | "
                              f"p5 {old.loc['p5', c]:.3f} -> {stats.loc['p5', c]:.3f} | p95 {old.loc['p95', c]:.3f} -> {stats.loc['p95', c]:.3f}")
                break
        if "_forehead_visible" in diag:
            q = g_all["_forehead_visible"].quantile([0.01, 0.02, 0.05, 0.10, 0.25, 0.50])
            print("\n--- widoczne czoło / szerokość twarzy (do ustawienia progu HL_MIN_VISIBLE): " +
                  " | ".join(f"p{int(k * 100)} {v:.2f}" for k, v in q.items()))
        print(f"\nZapisano: {NORMS_DIR / (prefix + '_norms_' + a.tag + '.csv')} oraz {prefix}_norms_{a.tag}_extra.csv")
    print(f"Surowe cechy (do kalibracji progów): {raw_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--target", type=int, default=800)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--tag", default="v4")
    ap.add_argument("--min-age", type=int, default=20)
    ap.add_argument("--gender-source", choices=["detector", "utk"], default="detector")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--trim", type=float, default=4.0)
    ap.add_argument("--stats-only", action="store_true")
    a = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DIR / f"norms_{a.tag}_raw.csv"
    seen_path = RAW_DIR / f"norms_{a.tag}_seen.csv"
    if not a.stats_only:
        if not a.folder:
            sys.exit("Podaj folder ze zdjęciami.")
        collect(a, raw_path, seen_path)
    finalize(a, raw_path, seen_path)


if __name__ == "__main__":
    main()