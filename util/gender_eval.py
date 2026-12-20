import argparse
import os
import cv2
import regression_lib as lib
from src.gender import get_app


def detect(app, img):
    try:
        faces = app.get(img)
    except Exception:
        return None
    if not faces:
        return None
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    sex = getattr(f, "sex", None)
    if sex is not None:
        return "Woman" if sex == "F" else "Man"
    return "Woman" if int(f.gender) == 0 else "Man"


def pad(img, frac=0.30):
    p = int(frac * min(img.shape[:2]))
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(127, 127, 127))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default=os.environ.get("STYLIZZER_TEST_PHOTOS", "testy"))
    a = ap.parse_args()
    app = get_app()
    stats = {"A": [0, 0, 0], "B": [0, 0, 0]} 
    print(f"{'zdjęcie':26s} {'opis':6s} {'A: jak w produkcji':20s} {'B: z marginesem 30%':20s}")
    for ph in lib.read_photos(lib.abspath(a.photos)):
        img = lib.load_image(ph["path"])
        if img is None:
            continue
        res = {"A": detect(app, img), "B": detect(app, pad(img))}
        for v, r in res.items():
            stats[v][0] += 1
            stats[v][1] += r is not None
            stats[v][2] += r == ph["gender"]
        mark = lambda r: "brak" if r is None else (r + (" OK" if r == ph["gender"] else " BŁĄD"))
        print(f"{ph['path'].stem:26s} {ph['gender']:6s} {mark(res['A']):20s} {mark(res['B']):20s}")
    print()
    for v, label in (("A", "jak w produkcji"), ("B", "z marginesem 30%")):
        n, det, ok = stats[v]
        if n:
            print(f"{label:18s} wykryto {det}/{n} ({100 * det / n:.0f}%), trafnie {ok}/{det} wykrytych" + (f" ({100 * ok / det:.0f}%)" if det else ""))
    print("Gdy B wykrywa więcej niż A, a trafność nie spada, poprawka z marginesem jest bezpieczna dla produkcji.")


if __name__ == "__main__":
    main()