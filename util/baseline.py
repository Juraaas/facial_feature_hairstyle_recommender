"""Test regresji silnika rekomendacji na zdjęciach testowych.

  python util/baseline.py record    --photos testy   zapisz wzorzec (po świadomej zmianie silnika)
  python util/baseline.py check     --photos testy   porównaj z wzorcem (exit 1 przy zmianach)
  python util/baseline.py stability --photos testy   stabilność: lustro, JPEG, jasność, pary (np. okulary)
  python util/baseline.py review    --photos testy   pakiet dla eksperta (anonimowe zdjęcia + arkusz ocen)
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import regression_lib as lib

BASELINE = lib.ROOT / "tests" / "baseline" / "engine_baseline.json"
KINDS = ["mirror", "jpeg60", "dark", "bright"]


def collect(photos_dir):
    results, names, imgs = {}, {}, {}
    for ph in lib.read_photos(photos_dir):
        pid = ph["id"]
        names[pid] = ph["path"].name
        img = lib.load_image(ph["path"])
        if img is None:
            results[pid] = {"status": "unreadable", "gender": ph["gender"]}
            continue
        t0 = time.perf_counter()
        r = lib.run_array(img, ph["gender"])
        r["gender_detected"] = lib.detect_gender_safe(img)
        results[pid] = r
        imgs[pid] = (img, ph["gender"])
        print(f"  {pid}  {ph['path'].name:30s} {r['status']:18s} {time.perf_counter() - t0:4.1f}s")
    return results, names, imgs


def cmd_record(a):
    results, _names, _imgs = collect(lib.abspath(a.photos))
    ok = sum(1 for r in results.values() if r.get("status") == "ok")
    if ok < max(1, len(results) // 2):
        lib.summary(results)
        sys.exit(f"\nNie zapisuję wzorca: tylko {ok} z {len(results)} zdjęć przetworzono poprawnie. Najpierw usuń przyczynę błędów.")
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    payload = {"created": datetime.now(timezone.utc).isoformat(), "photos": results}
    BASELINE.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nZapisano wzorzec: {BASELINE}")
    lib.summary(results)


def cmd_check(a):
    if not BASELINE.exists():
        sys.exit("Brak wzorca. Najpierw: python util/baseline.py record --photos testy")
    base = json.loads(BASELINE.read_text(encoding="utf-8"))["photos"]
    results, _names, _imgs = collect(lib.abspath(a.photos))
    problems, notes = lib.compare(base, results)
    for n in notes:
        print("uwaga:", n)
    if problems:
        print(f"\nZMIANY WZGLĘDEM WZORCA ({len(problems)}):")
        for p in problems:
            print("  -", p)
        print("\nJeśli zmiana jest zamierzona: python util/baseline.py record --photos testy (i zacommituj nowy wzorzec).")
        sys.exit(1)
    print("\nBez zmian względem wzorca.")
    lib.summary(results)


def compare_pairs(photos_dir, results, names):
    pf = photos_dir / "pairs.csv"
    if not pf.exists():
        return
    by_stem = {Path(n).stem.lower(): pid for pid, n in names.items()}
    print("\n=== pary zdjęć (np. z okularami i bez; plik pairs.csv: a,b) ===")
    with open(pf, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            a_name, b_name = (row.get("a") or "").strip(), (row.get("b") or "").strip()
            pa, pb = by_stem.get(a_name.lower()), by_stem.get(b_name.lower())
            if not pa or not pb:
                print(f"  brak zdjęcia dla pary {a_name} / {b_name}")
                continue
            ra, rb = results[pa], results[pb]
            if ra["status"] != "ok" or rb["status"] != "ok":
                print(f"  {a_name} vs {b_name}: {ra['status']} / {rb['status']}")
                continue
            d = {k: abs(ra["features"][k] - rb["features"][k]) for k in ra["features"]}
            worst = [(k, round(d[k], 3)) for k in sorted(d, key=d.get, reverse=True)[:3]]
            flips = [k for k in ra["traits"] if k != "coverage" and ra["traits"][k] != rb["traits"].get(k) and not k.startswith("sig_")]
            common = len(set(lib.top_names(ra)) & set(lib.top_names(rb)))
            print(f"  {a_name} vs {b_name}: największe różnice cech {worst}; zmienione cechy {flips}; wspólne w top 3: {common}/3")


def _regret(base, cur):
    scores = {s["name"]: s["score"] for s in base["top"]}
    vals = sorted(scores.values())
    best = base["top"][0]["score"]
    median = vals[len(vals) // 2]
    chosen = scores.get(cur["top"][0]["name"], vals[0])       # styl spoza listy: zakładamy najgorszy znany wynik
    denom = max(best - median, 0.05 * (best - vals[0]), 1e-9)
    return min(1.0, max(0.0, (best - chosen) / denom))


def _p95(values):
    v = sorted(values)
    return v[int(round(0.95 * (len(v) - 1)))] if v else 0.0


def cmd_stability(a):
    photos_dir = lib.abspath(a.photos)
    results, names, imgs = collect(photos_dir)
    runs, set_changed, order_only, top1_changed, flips = Counter(), Counter(), Counter(), Counter(), Counter()
    regrets = {k: [] for k in KINDS}
    print("\n=== stabilność na łagodne zaburzenia zdjęcia ===")
    for pid, (img, gender) in imgs.items():
        base = results[pid]
        if base["status"] != "ok":
            continue
        for kind in KINDS:
            cur = lib.run_array(lib.perturb(img, kind), gender)
            runs[kind] += 1
            if cur["status"] != "ok":
                set_changed[kind] += 1
                top1_changed[kind] += 1
                regrets[kind].append(1.0)
                print(f"  {names[pid]:30s} {kind:7s} -> {cur['status']}")
                continue
            d = {k: abs(base["features"][k] - cur["features"][k]) for k in base["features"]}
            kmax = max(d, key=d.get)
            tflips = [k for k in base["traits"]
                      if k != "coverage" and not k.startswith("sig_") and base["traits"][k] != cur["traits"].get(k)]
            for k in tflips:
                flips[k] += 1
            b3, c3 = lib.top_names(base), lib.top_names(cur)
            sc = set(b3) != set(c3)
            oc = b3 != c3
            set_changed[kind] += sc
            order_only[kind] += (oc and not sc)
            top1_changed[kind] += (b3[:1] != c3[:1])
            r = _regret(base, cur)
            regrets[kind].append(r)
            verdict = "SKŁAD ZMIENIONY" if sc else ("zmieniona kolejność" if oc else "bez zmian")
            print(f"  {names[pid]:30s} {kind:7s} max zmiana {kmax}={d[kmax]:.3f} | zmienione klasy: {len(tflips)} | top 3: {verdict} | strata 1. miejsca {r:.2f}")
    print("\nPo zaburzeniu: skład trójki zmieniony | tylko kolejność | inne 1. miejsce | strata 1. miejsca (śr. / p95; 0 = brak, 1 = jak mediana stylów):")
    for kind in KINDS:
        if runs[kind]:
            n = runs[kind]
            rg = regrets[kind]
            print(f"  {kind:7s} {100 * set_changed[kind] / n:5.1f}% | {100 * order_only[kind] / n:5.1f}% | {100 * top1_changed[kind] / n:5.1f}% | "
                  f"{sum(rg) / len(rg):.3f} / {_p95(rg):.2f}   (n={n})")
    print("Klasy opisowe, które najczęściej zmieniają się po zaburzeniu:", flips.most_common(6))
    compare_pairs(photos_dir, results, names)


def cmd_review(a):
    results, _names, imgs = collect(lib.abspath(a.photos))
    out = lib.ROOT / "expert_kit"
    (out / "zdjecia").mkdir(parents=True, exist_ok=True)
    rows = []
    for pid, r in results.items():
        if r.get("status") != "ok":
            continue
        import cv2
        cv2.imwrite(str(out / "zdjecia" / f"{pid}.jpg"), imgs[pid][0])
        top = lib.top_names(r, 5)
        rows.append([pid, r["gender"], *top, "", "", "", ""])
    with open(out / "arkusz_ocen_twarzy.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "plec", "top1", "top2", "top3", "top4", "top5",
                    "ocena top1 (0/1/2)", "ocena top2 (0/1/2)", "ocena top3 (0/1/2)", "najlepsza fryzura wg eksperta (z katalogu)"])
        w.writerows(rows)
    print(f"\nPakiet dla eksperta: {out}")
    print("Zdjęcia pokazuj wyłącznie osobom, które wyraziły na to zgodę.")


def cmd_crops(a):
    import cv2
    out = lib.ROOT / "expert_kit" / "crops"
    out.mkdir(parents=True, exist_ok=True)
    for ph in lib.read_photos(lib.abspath(a.photos)):
        img = lib.load_image(ph["path"])
        if img is not None:
            cv2.imwrite(str(out / f"{ph['path'].stem}.jpg"), img)
    print("Zapisano przycięcia 512x512 w:", out)


def cmd_hairline(a):
    import cv2
    from src.geometry import FaceGeometry
    from src import hair_segmentation as hs
    out = lib.ROOT / "expert_kit" / "hairline"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{'zdjęcie':26s} {'stara':>6s} {'nowa':>6s} {'pkt 10':>7s} {'brwi':>5s}   wysokość/szerokość twarzy: stara | nowa | pkt 10   widoczne czoło/szer.")
    for ph in lib.read_photos(lib.abspath(a.photos)):
        img = lib.load_image(ph["path"])
        if img is None:
            continue
        lm = lib.detector().detect(img)
        if lm is None:
            print(f"{ph['path'].stem:26s} brak twarzy")
            continue
        geo = FaceGeometry(lm)
        hair, skin = hs.segment_face(img)
        fw = geo.face_width()
        cx = float((lm[234][0] + lm[454][0]) / 2)
        brow = float(geo.brow_line_y())
        y_old = hs.find_hairline_y_legacy(hair, fw)
        y_new = hs.find_hairline_y(hair, fw, skin_mask=skin, brow_y=brow, center_x=cx)
        y_lm = float(lm[10][1])
        chin = float(geo.chin()[1])

        def ratio(y):
            return f"{(chin - y) / fw:.2f}" if y is not None else " -  "

        visible = f"{(brow - y_new) / fw:.2f}" if y_new is not None else " -  "
        vis = img.copy()
        h, w = vis.shape[:2]
        for y, color in ((y_old, (0, 0, 255)), (y_new, (0, 200, 0)), (y_lm, (255, 120, 0)), (brow, (0, 220, 220))):
            if y is not None:
                cv2.line(vis, (0, int(y)), (w - 1, int(y)), color, 1)
        cv2.imwrite(str(out / f"{ph['path'].stem}.jpg"), vis)
        print(f"{ph['path'].stem:26s} {str(y_old):>6s} {str(y_new):>6s} {y_lm:7.0f} {brow:5.0f}   {ratio(y_old)} | {ratio(y_new)} | {ratio(y_lm)}        {visible}")
    print("Obrazy z liniami zapisano w:", out, "(czerwona = stara metoda, zielona = nowa, niebieska = punkt 10, żółta = brwi)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["record", "check", "stability", "review", "crops", "hairline"])
    ap.add_argument("--photos", default=os.environ.get("STYLIZZER_TEST_PHOTOS", "testy"))
    a = ap.parse_args()
    {"record": cmd_record, "check": cmd_check, "stability": cmd_stability, "review": cmd_review,
     "crops": cmd_crops, "hairline": cmd_hairline}[a.command](a)


if __name__ == "__main__":
    main()