import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from src import face_traits as ft 
from src import rules as rl                

FEATS = ["face_ratio", "jaw_ratio", "jaw_to_height", "cheekbone_to_jaw", "eye_ratio", "lip_ratio", "nose_position",
         "lower_face_ratio", "chin_prominence", "symmetry", "upper_third", "middle_third", "lower_third",
         "thirds_balance", "core_ratio"]


def need(f, g, hair, hl):
    tr = ft.interpret_face(f, g)
    tr["hair_type"], tr["hairline"] = hair, hl
    return rl.apply_rules(tr, gender=g)


def cos_matrix(A):
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
    return An @ An.T


def fit_bias(S0, cap, iters=600, eta=0.4):
    n = S0.shape[1]
    b = np.zeros(n)
    gap = float(np.mean(S0.max(1) - np.median(S0, axis=1)))
    tgt = 1.0 / n
    for _ in range(iters):
        share = np.bincount((S0 + b).argmax(1), minlength=n) / len(S0)
        b = np.clip(b + eta * gap * (tgt - share) * n * 0.3, -cap * gap, cap * gap)
    return b, gap


def summary(S_use, S0, n, label):
    N = len(S0)
    top1 = S_use.argmax(1)
    order = np.argsort(-S_use, axis=1)
    sh = np.bincount(top1, minlength=n) / N
    ent = -(sh[sh > 0] * np.log(sh[sh > 0])).sum() / math.log(n)
    app = np.bincount(order[:, :3].ravel(), minlength=n) / (3 * N) * n
    raw_rank = np.argsort(np.argsort(-S0, axis=1), axis=1)[np.arange(N), top1] + 1
    return (f"  {label:34s} max 1. miejsce {100 * sh.max():3.0f}% | entropia {ent:.2f} | fryzur z >=2% jako 1.: {int((sh >= .02).sum()):2d}/{n} | "
            f"w top 3 (1.0 = równo): min {app.min():.2f}, max {app.max():.2f} | wybrana w surowym top 3: {100 * np.mean(raw_rank <= 3):3.0f}%")


def mmr_top3(S, C, lam):
    N = S.shape[0]
    out = np.zeros((N, 3), int)
    lo, hi = S.min(1, keepdims=True), S.max(1, keepdims=True)
    Sn = (S - lo) / np.maximum(hi - lo, 1e-9)
    for i in range(N):
        chosen = [int(Sn[i].argmax())]
        for _ in range(2):
            sc = Sn[i] - lam * np.max(C[chosen], axis=0)
            sc[chosen] = -9
            chosen.append(int(sc.argmax()))
        out[i] = chosen
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="audit_out/norms_v4_raw.csv")
    ap.add_argument("--male", default="backend/data/hairstyles.json")
    ap.add_argument("--female", default="backend/data/hairstyles_female.json")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = pd.read_csv(ROOT / a.raw)
    if "core_ratio" not in df.columns:
        df["core_ratio"] = df["face_ratio"] * (1 - df["upper_third"])
    rng = np.random.default_rng(a.seed)
    rows = [{"gender": r["gender"], "f": {k: float(r[k]) for k in FEATS},
             "hair": rng.choice(["straight", "wavy", "curly", "coily", None], p=[.55, .25, .12, .05, .03]),
             "hl": rng.choice([None, "normal", "uneven", "receding"], p=[.45, .38, .09, .08])} for _, r in df.iterrows()]

    for g, path in (("Man", a.male), ("Woman", a.female)):
        catalog = json.loads((ROOT / path).read_text(encoding="utf-8"))["styles"]
        styles = [s["name"] for s in catalog]
        rs = [r for r in rows if r["gender"] == g]
        dims = list(need(rs[0]["f"], g, None, None).keys())
        A = np.array([[float(s["attributes"].get(d, 0.0)) for d in dims] for s in catalog])
        unknown = sorted({k for s in catalog for k in s["attributes"]} - set(dims))
        n, N = len(styles), len(rs)
        U = np.array([[need(r["f"], g, r["hair"], r["hl"])[d] for d in dims] for r in rs])
        S0 = (U @ A.T) / np.maximum(np.abs(U).sum(1, keepdims=True), 1e-9)
        C = cos_matrix(A)
        order = np.argsort(-S0, axis=1)
        Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9)

        print(f"\n{'=' * 8} {'MĘŻCZYŹNI' if g == 'Man' else 'KOBIETY'}: {N} twarzy, {n} fryzur {'=' * 8}")
        if unknown:
            print(f"UWAGA: atrybuty fryzur, których reguły nie używają (ignorowane): {unknown}")
        print(f"{'fryzura':26s} masa  najbliższa (podobieństwo)        1.m   top3   nisza: potrzeby twarzy, dla których jest 1.")
        for i, s in enumerate(styles):
            won, t3 = order[:, 0] == i, (order[:, :3] == i).any(1)
            nn = max((C[i, j], styles[j]) for j in range(n) if j != i)
            niche = "-"
            if won.sum() >= 5:
                m = Un[won].mean(0)
                top = np.argsort(-np.abs(m))[:3]
                niche = " ".join(f"{m[k]:+.1f}{dims[k]}" for k in top)
            flag = "  <- nigdy w top 3" if t3.sum() == 0 else ""
            print(f"{s:26s} {A[i].sum():4.1f}  {nn[1][:24]:24s} {nn[0]:.2f}   {100 * won.mean():4.0f}%  {100 * t3.mean():4.0f}%   {niche}{flag}")

        dup = sorted(((C[i, j], styles[i], styles[j]) for i in range(n) for j in range(i + 1, n) if C[i, j] >= 0.93), reverse=True)
        print("\nPodobne pary (cosinus >= 0.93: dzielą tę samą niszę):", "; ".join(f"{x} ~ {y} ({c:.2f})" for c, x, y in dup) or "brak")

        print("\nRównowaga szans i koszt korekty (strata = jak często wybrana fryzura nie jest w surowym top 3):")
        print(summary(S0, S0, n, "obecnie"))
        for cap in (0.25, 0.5):
            b, gap = fit_bias(S0, cap)
            print(summary(S0 + b, S0, n, f"korekta popularności (limit {cap})"))
        base3 = order[:, :3]
        d0 = np.mean([1 - np.mean([C[t[0], t[1]], C[t[0], t[2]], C[t[1], t[2]]]) for t in base3])
        parts = []
        for lam in (0.3, 0.6, 1.0):
            T = mmr_top3(S0, C, lam)
            d = np.mean([1 - np.mean([C[t[0], t[1]], C[t[0], t[2]], C[t[1], t[2]]]) for t in T])
            raw_rank = np.argsort(np.argsort(-S0, axis=1), axis=1)
            parts.append(f"MMR {lam}: {d:.2f} (śr. pozycja surowa {np.mean([raw_rank[i, T[i]].mean() + 1 for i in range(N)]):.1f})")
        print(f"  różnorodność trójki (1 - średnie podobieństwo): obecnie {d0:.2f} | " + " | ".join(parts))


if __name__ == "__main__":
    main()