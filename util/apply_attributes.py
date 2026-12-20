"""Wstawia atrybuty fryzur z jednej tabeli do plików katalogów (reszta pól: opisy, tagi, obrazy, zostaje bez zmian).

  python util/apply_attributes.py            # tylko pokazuje różnice
  python util/apply_attributes.py --write    # zapisuje (kopia zapasowa obok pliku: *.bak)

Skala atrybutów (0 do 1), wspólna dla wszystkich fryzur:
  volume_top      wysokość i uniesienie na czubku              volume_sides   pełność po bokach (poziom policzków i szczęki)
  longer_hair     długość całkowita (0 = tuż przy skórze, 0.5 = do brody, 1 = poniżej ramion)
  fringe          zakrycie czoła                               curtain_fringe grzywka zasłonowa, rozchylona z przedziałkiem
  layers          warstwowe cięcie                             clean_lines    gładkie, ostre, wyraźnie zarysowane linie
  soft_texture    miękkość, fale, ruch                         textured_top   postrzępiona, rozczochrana góra
  asymmetry       asymetryczny, niewyśrodkowany kształt (przedziałek z boku, różne długości)
  short_sides     krótsze boki względem góry (tylko katalog męski)    updo   upięcie (tylko katalog damski)

Dodatkowe pole "versatility" (0 do 1): jak uniwersalna jest fryzura. Przy twarzy o słabych, niewyraźnych potrzebach
silnik skłania się ku fryzurom uniwersalnym (to nisza fryzur "bezpiecznych"; przy wyraźnych potrzebach pole nie ma znaczenia).
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MEN_DIMS = ["volume_top", "volume_sides", "short_sides", "longer_hair", "fringe", "curtain_fringe",
            "layers", "clean_lines", "soft_texture", "textured_top", "asymmetry"]
WOMEN_DIMS = ["volume_top", "volume_sides", "layers", "longer_hair", "fringe", "curtain_fringe",
              "clean_lines", "soft_texture", "textured_top", "updo", "asymmetry"]

MEN = {
    "Buzz Cut":         [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    "Crew Cut":         [0.4, 0.0, 0.9, 0.1, 0.0, 0.0, 0.0, 0.8, 0.0, 0.1, 0.1],
    "Comb Over":        [0.7, 0.0, 0.8, 0.3, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.9],
    "Slick Back":       [0.5, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2],
    "Quiff":            [1.0, 0.3, 0.5, 0.35, 0.1, 0.0, 0.0, 0.5, 0.4, 0.8, 0.4],
    "Classic Undercut": [1.0, 0.0, 1.0, 0.3, 0.0, 0.0, 0.0, 0.8, 0.0, 0.3, 0.3],
    "Textured Fringe":  [0.3, 0.6, 0.3, 0.4, 1.0, 0.2, 0.3, 0.0, 0.9, 0.6, 0.5],
    "Messy Crop":       [0.3, 0.4, 0.5, 0.2, 0.8, 0.0, 0.2, 0.0, 0.7, 1.0, 0.7],
    "French Crop":      [0.3, 0.2, 0.8, 0.1, 1.0, 0.0, 0.0, 0.5, 0.3, 0.4, 0.1],
    "Wolf Cut":         [1.0, 0.6, 0.2, 0.7, 0.7, 0.3, 1.0, 0.0, 0.7, 1.0, 0.6],
    "Modern Mullet":    [0.5, 0.3, 0.9, 0.8, 0.6, 0.1, 0.5, 0.2, 0.6, 0.7, 0.5],
    "Layered Medium":   [0.5, 0.6, 0.0, 0.8, 0.4, 0.3, 1.0, 0.2, 1.0, 0.2, 0.3],
    "Curtain Bangs":    [0.3, 0.6, 0.1, 0.7, 0.6, 1.0, 0.5, 0.3, 0.8, 0.2, 0.0],
    "Bro Flow":         [0.5, 0.8, 0.0, 0.9, 0.0, 0.3, 0.3, 0.0, 0.8, 0.2, 0.2],
    "Long Straight":    [0.0, 0.3, 0.0, 1.0, 0.1, 0.2, 0.3, 0.8, 0.3, 0.0, 0.0],
}

WOMEN = {
    "Pixie Cut":                [0.8, 0.0, 0.3, 0.0, 0.3, 0.0, 0.7, 0.3, 0.6, 0.0, 0.6],
    "Bob Classic":              [0.4, 0.5, 0.2, 0.3, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.1],
    "Textured Bob":             [0.4, 0.6, 0.8, 0.3, 0.1, 0.3, 0.3, 1.0, 0.6, 0.0, 0.5],
    "French Bob":               [0.3, 0.5, 0.2, 0.2, 1.0, 0.0, 0.7, 0.5, 0.0, 0.0, 0.0],
    "Wolf Cut":                 [1.0, 0.5, 1.0, 0.7, 0.8, 0.2, 0.0, 0.8, 1.0, 0.0, 0.5],
    "Lob (Long Bob)":           [0.4, 0.5, 0.4, 0.6, 0.0, 0.3, 0.6, 0.5, 0.0, 0.0, 0.3],
    "Soft Shag":                [0.5, 0.8, 0.9, 0.5, 0.6, 0.6, 0.0, 1.0, 0.5, 0.0, 0.4],
    "Curtain Fringe Medium":    [0.3, 0.6, 0.7, 0.6, 0.5, 1.0, 0.3, 0.8, 0.2, 0.0, 0.0],
    "Layered Medium":           [0.5, 0.6, 1.0, 0.6, 0.3, 0.5, 0.3, 0.9, 0.3, 0.0, 0.3],
    "Blunt Cut Medium":         [0.3, 0.3, 0.0, 0.6, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    "Butterfly Cut":            [0.5, 1.0, 1.0, 0.9, 0.2, 0.5, 0.0, 0.9, 0.4, 0.0, 0.2],
    "Long Layers":              [0.4, 0.6, 1.0, 1.0, 0.0, 0.4, 0.3, 1.0, 0.2, 0.0, 0.2],
    "Long Straight Blunt":      [0.2, 0.2, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    "Long with Curtain Fringe": [0.3, 0.5, 0.7, 1.0, 0.5, 1.0, 0.3, 0.8, 0.0, 0.0, 0.0],
    "Beach Waves":              [0.4, 0.8, 0.3, 0.9, 0.0, 0.3, 0.0, 1.0, 0.5, 0.0, 0.4],
    "Classic Updo":             [0.8, 0.0, 0.0, 0.4, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
    "Soft Bun":                 [0.6, 0.3, 0.3, 0.5, 0.3, 0.3, 0.4, 0.7, 0.3, 1.0, 0.3],
    "Braided Crown":            [0.6, 0.4, 0.3, 0.6, 0.0, 0.0, 0.5, 0.6, 0.8, 1.0, 0.2],
}

VERS_MEN = {"Buzz Cut": 0.5, "Crew Cut": 0.8, "Comb Over": 0.6, "Slick Back": 0.5, "Quiff": 0.6, "Classic Undercut": 0.6,
            "Textured Fringe": 0.7, "Messy Crop": 0.7, "French Crop": 0.6, "Wolf Cut": 0.3, "Modern Mullet": 0.2,
            "Layered Medium": 0.8, "Curtain Bangs": 0.6, "Bro Flow": 0.5, "Long Straight": 0.3}
VERS_WOMEN = {"Pixie Cut": 0.3, "Bob Classic": 0.7, "Textured Bob": 0.7, "French Bob": 0.5, "Wolf Cut": 0.3, "Lob (Long Bob)": 0.9,
              "Soft Shag": 0.6, "Curtain Fringe Medium": 0.8, "Layered Medium": 0.9, "Blunt Cut Medium": 0.6, "Butterfly Cut": 0.5,
              "Long Layers": 0.8, "Long Straight Blunt": 0.4, "Long with Curtain Fringe": 0.7, "Beach Waves": 0.7,
              "Classic Updo": 0.5, "Soft Bun": 0.7, "Braided Crown": 0.3}

TABLES = {"male": (MEN_DIMS, MEN, VERS_MEN), "female": (WOMEN_DIMS, WOMEN, VERS_WOMEN)}


def apply(path, dims, table, vers, write):
    data = json.loads(path.read_text(encoding="utf-8"))
    names = [s["name"] for s in data["styles"]]
    missing = sorted(set(names) - set(table) | set(names) - set(vers))
    extra = sorted(set(table) - set(names) | set(vers) - set(names))
    if missing or extra:
        raise SystemExit(f"{path.name}: niezgodne nazwy. Brak w tabeli: {missing}. Nadmiarowe w tabeli: {extra}")
    changed_styles = 0
    for s in data["styles"]:
        vals = table[s["name"]]
        assert len(vals) == len(dims), f"{s['name']}: oczekiwano {len(dims)} wartości, jest {len(vals)}"
        assert all(0.0 <= v <= 1.0 for v in vals), f"{s['name']}: wartość poza zakresem 0..1"
        new = dict(zip(dims, vals))
        old = s.get("attributes", {})
        diff = [f"{d} {old.get(d, '-')}->{new[d]}" for d in dims if old.get(d) != new[d]]
        v = vers[s["name"]]
        assert 0.0 <= v <= 1.0, f"{s['name']}: versatility poza zakresem 0..1"
        if s.get("versatility") != v:
            diff.append(f"versatility {s.get('versatility', '-')}->{v}")
        s["versatility"] = v
        if diff:
            changed_styles += 1
            print(f"  {s['name']:26s} " + ", ".join(diff))
        s["attributes"] = new
    print(f"{path.name}: zmieniono {changed_styles} z {len(names)} fryzur")
    if write:
        shutil.copyfile(path, str(path) + ".bak")
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"  zapisano {path} (kopia: {path.name}.bak)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--male", default="backend/data/hairstyles.json")
    ap.add_argument("--female", default="backend/data/hairstyles_female.json")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    for key, path in (("male", a.male), ("female", a.female)):
        dims, table, vers = TABLES[key]
        print(f"\n=== {key} ===")
        apply(ROOT / path, dims, table, vers, a.write)
    if not a.write:
        print("\n(tryb podglądu: nic nie zapisano; dodaj --write, aby zapisać)")


if __name__ == "__main__":
    main()