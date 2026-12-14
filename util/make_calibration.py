import argparse
from datetime import date
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PCTS = {"p10": 0.10, "p25": 0.25, "p50": 0.50, "p75": 0.75, "p90": 0.90}


def trim_outliers(df, z=4.0):
    keep = pd.Series(True, index=df.index)
    for col in df.columns:
        med = df[col].median()
        mad = (df[col] - med).abs().median() * 1.4826
        if mad > 0:
            keep &= ((df[col] - med).abs() <= z * mad)
    return df[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v4")
    ap.add_argument("--trim", type=float, default=4.0)
    ap.add_argument("--out", default="backend/src/calibration.py")
    a = ap.parse_args()

    raw = ROOT / "audit_out" / f"norms_{a.tag}_raw.csv"
    df = pd.read_csv(raw)
    if "core_ratio" not in df.columns:
        df["core_ratio"] = df["face_ratio"] * (1.0 - df["upper_third"])
    feats = [c for c in df.columns if c not in ("file_id", "gender") and not c.startswith("_") and c != "thirds_balance"]

    lines = [
        "# PLIK GENEROWANY przez util/make_calibration.py. Nie edytuj ręcznie.",
        f"# Źródło: {raw.name}, wygenerowano {date.today().isoformat()}",
        "# Kotwice: sygnał cechy rośnie od 0 w medianie (p50) do 1 w p90 lub p10 (osobno dla płci).",
        "ANCHORS = {",
    ]
    for gender in ("Man", "Woman"):
        g = trim_outliers(df[df["gender"] == gender][feats], a.trim)
        lines.append(f'    "{gender}": {{  # n = {len(g)}')
        for f in feats:
            q = {k: round(float(g[f].quantile(v)), 4) for k, v in PCTS.items()}
            lines.append(f'        "{f}": {q},')
        lines.append("    },")
    lines.append("}")
    out = ROOT / a.out
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Zapisano:", out)


if __name__ == "__main__":
    main()