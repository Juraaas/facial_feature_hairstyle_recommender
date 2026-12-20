"""Dopasowuje warstwę równowagi do aktualnych reguł i katalogów i zapisuje backend/data/style_balance.json.

  python util/fit_style_balance.py [--raw audit_out/norms_v5_raw.csv] [--floor 0.5] [--bias-cap 0.5] [--prior 2.0] [--mmr 0.8]

Warstwa równowagi składa się z czterech elementów (wszystkie widoczne w pliku JSON i w raporcie):
  1. prior uniwersalności: przy twarzy o słabych, niewyraźnych potrzebach silnik premiuje fryzury uniwersalne
     (pole "versatility" w katalogu); przy wyraźnych potrzebach prior wygasa do zera,
  2. próg jakości (floor): do top 3 mogą trafić tylko fryzury, których dopasowanie leży w górnej części drogi
     między medianą a najlepszą fryzurą dla tej twarzy. Korekty niżej nie wciągną fryzury, która do twarzy nie pasuje,
  3. korekta popularności (bias): mała stała poprawka dla każdej fryzury, dobrana na populacji twarzy tak, żeby
     żadna fryzura nie dominowała; ograniczona do bias-cap razy typowa różnica najlepsza-mediana,
  4. różnicowanie trójki (MMR): kolejne fryzury w top 3 są karane za podobieństwo do już wybranych.
Po zmianie reguł, norm lub atrybutów uruchom ten skrypt ponownie.
"""
import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from catalog_audit import FEATS, cos_matrix, need, ROOT


def population(raw, seed):
    df = pd.read_csv(ROOT / raw)
    if "core_ratio" not in df.columns:
        df["core_ratio"] = df["face_ratio"] * (1 - df["upper_third"])
    rng = np.random.default_rng(seed)
    return [{"gender": r["gender"], "f": {k: float(r[k]) for k in FEATS},
             "hair": rng.choice(["straight", "wavy", "curly", "coily", None], p=[.55, .25, .12, .05, .03]),
             "hl": rng.choice([None, "normal", "uneven", "receding"], p=[.45, .38, .09, .08])} for _, r in df.iterrows()]


def prepare(rows, g, path):
    catalog = json.loads((ROOT / path).read_text(encoding="utf-8"))["styles"]
    rs = [r for r in rows if r["gender"] == g]
    dims = list(need(rs[0]["f"], g, None, None).keys())
    A = np.array([[float(s["attributes"].get(d, 0.0)) for d in dims] for s in catalog])
    U = np.array([[need(r["f"], g, r["hair"], r["hl"])[d] for d in dims] for r in rs])
    S0 = (U @ A.T) / np.maximum(np.abs(U).sum(1, keepdims=True), 1e-9)
    strength = np.abs(U).sum(1)
    return {"styles": [s["name"] for s in catalog], "vers": np.array([float(s.get("versatility", 0.5)) for s in catalog]),
            "A": A, "C": cos_matrix(A), "S0": S0, "strength": strength, "N": len(rs), "n": len(catalog),
            "gap": float(np.mean(S0.max(1) - np.median(S0, axis=1))), "scale": float(np.median(strength))}


def eligible(base, floor):
    med = np.median(base, axis=1, keepdims=True)
    best = base.max(1, keepdims=True)
    return base >= med + floor * (best - med)


def fit_bias(base, mask, cap_abs, iters=800, eta=0.4):
    n = base.shape[1]
    b = np.zeros(n)
    gap = float(np.mean(base.max(1) - np.median(base, axis=1)))
    for _ in range(iters):
        top = np.where(mask, base + b, -1e9).argmax(1)
        share = np.bincount(top, minlength=n) / len(base)
        b = np.clip(b + eta * gap * (1.0 / n - share) * n * 0.3, -cap_abs, cap_abs)
    return b


def mmr_pick(final, mask, C, lam):
    N = final.shape[0]
    out = np.zeros((N, 3), int)
    for i in range(N):
        idx = np.where(mask[i])[0]
        if len(idx) < 3:                                   
            rest = [j for j in np.argsort(-final[i]) if j not in idx]
            idx = np.array(list(idx) + rest[:3 - len(idx)])
        lo, hi = final[i, idx].min(), final[i, idx].max()
        norm = {j: (final[i, j] - lo) / ((hi - lo) or 1.0) for j in idx}
        chosen = [max(idx, key=lambda j: final[i, j])]
        while len(chosen) < 3:
            cand = [j for j in idx if j not in chosen]
            chosen.append(max(cand, key=lambda j: norm[j] - lam * max(C[j, c] for c in chosen)))
        out[i] = chosen
    return out


def layer(p, prior, floor, cap, lam):
    S0, n, N = p["S0"], p["n"], p["N"]
    weak = np.clip(1.0 - p["strength"] / p["scale"], 0.0, 1.0)
    base = S0 + prior * p["gap"] * weak[:, None] * p["vers"][None, :]
    mask = eligible(base, floor)
    bias = fit_bias(base, mask, cap * p["gap"])
    T = mmr_pick(base + bias[None, :], mask, p["C"], lam)
    return base, mask, bias, T


def metrics(T, p, label):
    n, N, C, S0 = p["n"], p["N"], p["C"], p["S0"]
    sh = np.bincount(T[:, 0], minlength=n) / N
    ent = -(sh[sh > 0] * np.log(sh[sh > 0])).sum() / math.log(n)
    app = np.bincount(T.ravel(), minlength=n) / (3 * N) * n
    div = np.mean([1 - np.mean([C[t[0], t[1]], C[t[0], t[2]], C[t[1], t[2]]]) for t in T])
    raw_rank = np.argsort(np.argsort(-S0, axis=1), axis=1)
    pos = np.mean([raw_rank[i, T[i]].mean() + 1 for i in range(N)])
    top1 = np.mean(raw_rank[np.arange(N), T[:, 0]] + 1 <= 3)
    return (f"  {label:28s} max 1. miejsce {100 * sh.max():3.0f}% | entropia {ent:.2f} | >=2% jako 1.: {int((sh >= .02).sum()):2d}/{n} | top 3 min/max {app.min():.2f}/{app.max():.2f} | "
            f"różnorodność {div:.2f} | śr. pozycja trójki w surowym rankingu {pos:.1f} | nr 1 w surowym top 3: {100 * top1:3.0f}%"), sh, app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="audit_out/norms_v5_raw.csv")
    ap.add_argument("--male", default="backend/data/hairstyles.json")
    ap.add_argument("--female", default="backend/data/hairstyles_female.json")
    ap.add_argument("--out", default="backend/data/style_balance.json")
    ap.add_argument("--floor", type=float, default=0.5)
    ap.add_argument("--bias-cap", type=float, default=0.5)
    ap.add_argument("--prior", type=float, default=2.0)
    ap.add_argument("--mmr", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rows = population(a.raw, a.seed)
    out = {"version": 2, "generated": date.today().isoformat(), "source": Path(a.raw).name,
           "params": {"floor": a.floor, "bias_cap": a.bias_cap, "prior": a.prior, "mmr": a.mmr}}
    for g, path in (("Man", a.male), ("Woman", a.female)):
        p = prepare(rows, g, path)
        n, N, styles = p["n"], p["N"], p["styles"]
        base, mask, bias, T = layer(p, a.prior, a.floor, a.bias_cap, a.mmr)
        print(f"\n{'=' * 8} {'MĘŻCZYŹNI' if g == 'Man' else 'KOBIETY'}: {N} twarzy, {n} fryzur {'=' * 8}")
        print(f"typowa różnica najlepsza-mediana: {p['gap']:.3f} | skala potrzeb: {p['scale']:.1f} | dopuszczonych do top 3 średnio {mask.sum(1).mean():.1f} z {n} fryzur na twarz")
        raw_top = np.argsort(-p["S0"], 1)[:, :3]
        print(metrics(raw_top, p, "surowo (bez warstwy)")[0])
        line, sh1, sh3 = metrics(T, p, f"z warstwą (próg {a.floor}, MMR {a.mmr})")
        print(line)
        print(f"\n  {'fryzura':26s} 1.m końcowo  w top 3 (1.0 = równo)  dopuszczona  korekta   versatility")
        for i in np.argsort(-sh1):
            print(f"  {styles[i]:26s} {100 * sh1[i]:5.1f}%       {sh3[i]:5.2f}            {100 * mask[:, i].mean():4.0f}%      {bias[i] / p['gap']:+.2f}      {p['vers'][i]:.1f}")
        out[g] = {"bias": {s: round(float(b), 4) for s, b in zip(styles, bias)}, "prior_lambda": round(a.prior * p["gap"], 4),
                  "need_scale": round(p["scale"], 3), "floor": a.floor, "mmr_lambda": a.mmr}

    path = ROOT / a.out
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nZapisano: {path}")


if __name__ == "__main__":
    main()