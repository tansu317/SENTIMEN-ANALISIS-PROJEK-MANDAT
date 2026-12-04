# -*- coding: utf-8 -*-
"""
05 - QUALITY MAPPING
Memetakan sentimen (tahap 03) dan isu/dimensi (tahap 04) menjadi skor per dimensi kualitas,
serta membandingkan IndoBERT vs Unsupervised vs LLM (RQ2 & RQ3).

Skor dimensi (Perceived Quality Index):
    PQI   = (jumlah Positive - jumlah Negative) / n          (rentang -1 .. +1)
    Skor  = (PQI + 1) * 50                                    (rentang 0 .. 100; 50 = netral)
dihitung hanya pada ulasan yang menyebut dimensi tersebut.

Keterbatasan (cantumkan di laporan): sentimen dihitung per ULASAN, bukan per aspek;
ulasan yang menyebut beberapa dimensi akan memberi polaritas yang sama ke semuanya.

Luaran : data/05_quality_by_dimension.csv
         data/05_quality_by_app_dimension.csv
         data/05_method_agreement.csv
         figures/05_*.png
"""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import cohen_kappa_score

from common import (DATA_DIR, FIG_DIR, INDOBERT_CSV, INFO_DIMS, ISSUE_CSV, LLM_CSV, SENTIMENTS,
                    SERVICE_DIMS, UNSUP_CSV, evaluate_against_gold, load_csv, plt, savefig)

METHODS = {
    "IndoBERT": (INDOBERT_CSV, "sentiment_indobert"),
    "Unsupervised": (UNSUP_CSV, "sentiment_unsup"),
    "LLM (Granite)": (LLM_CSV, "sentiment_llm"),
}


def pqi_stats(sub: pd.DataFrame, col: str) -> dict:
    n = len(sub)
    pos = (sub[col] == "Positive").sum()
    neu = (sub[col] == "Neutral").sum()
    neg = (sub[col] == "Negative").sum()
    idx = (pos - neg) / n if n else np.nan
    return {"n": n, "pos_%": 100 * pos / n if n else np.nan,
            "neu_%": 100 * neu / n if n else np.nan,
            "neg_%": 100 * neg / n if n else np.nan,
            "skor": (idx + 1) * 50 if n else np.nan}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", default="IndoBERT", choices=list(METHODS))
    parser.add_argument("--min-n", type=int, default=30,
                        help="minimum ulasan per sel agar skor ditampilkan")
    args, _ = parser.parse_known_args()

    df = load_csv(ISSUE_CSV, "python 04_issue_extraction.py")

    # ---------- Gabungkan label sentimen dari metode yang tersedia ----------
    available = {}
    for name, (path, col) in METHODS.items():
        if path.exists():
            m = pd.read_csv(path, usecols=["reviewId", col]).drop_duplicates("reviewId")
            df = df.merge(m, on="reviewId", how="left")
            available[name] = col
        else:
            print(f"(lewati {name}: {path.name} belum ada)")
    if not available:
        raise SystemExit("Belum ada hasil sentimen. Jalankan 03a / 03b / 03c dulu.")
    if args.primary not in available:
        args.primary = next(iter(available))
        print(f"Metode utama tidak tersedia, memakai: {args.primary}")
    pcol = available[args.primary]
    print(f"Metode utama: {args.primary}  | metode tersedia: {', '.join(available)}")

    # ---------- RQ2: perbandingan metode ----------
    rows, gold_rows = [], []
    for (na, ca), (nb, cb) in combinations(available.items(), 2):
        m = df[[ca, cb]].dropna()
        m = m[m[ca].isin(SENTIMENTS) & m[cb].isin(SENTIMENTS)]
        if len(m):
            rows.append({"metode_A": na, "metode_B": nb, "n": len(m),
                         "agreement_%": 100 * (m[ca] == m[cb]).mean(),
                         "cohen_kappa": cohen_kappa_score(m[ca], m[cb], labels=SENTIMENTS)})
    for name, col in available.items():
        g = evaluate_against_gold(df, col, name, f"05_gold_{name.split()[0].lower()}")
        if g:
            gold_rows.append(g)

    if rows:
        agree = pd.DataFrame(rows)
        agree.to_csv(DATA_DIR / "05_method_agreement.csv", index=False)
        print("\n=== Kesepakatan antar-metode ===")
        print(agree.round(3).to_string(index=False))
        names = list(available)
        mat = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
        for r in rows:
            mat.loc[r["metode_A"], r["metode_B"]] = mat.loc[r["metode_B"], r["metode_A"]] = r["cohen_kappa"]
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(mat, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax)
        ax.set_title("Cohen's kappa antar-metode")
        savefig("05_1_kappa_antar_metode.png")
    if gold_rows:
        gtab = pd.DataFrame(gold_rows)
        gtab.to_csv(DATA_DIR / "05_method_vs_gold.csv", index=False)
        print("\n=== Metode vs gold sample ===")
        print(gtab.round(3).to_string(index=False))

    # ---------- RQ3: skor per dimensi kualitas ----------
    all_dims = INFO_DIMS + SERVICE_DIMS
    recs = []
    for name, col in available.items():
        valid = df[df[col].isin(SENTIMENTS)]
        recs.append({"metode": name, "dimensi": "(Semua ulasan)", "tipe": "baseline",
                     **pqi_stats(valid, col)})
        for dim in all_dims:
            sub = valid[valid[f"dim_{dim}"] == 1]
            recs.append({"metode": name, "dimensi": dim,
                         "tipe": "informasi" if dim in INFO_DIMS else "layanan",
                         **pqi_stats(sub, col)})
    qd = pd.DataFrame(recs)
    qd["catatan"] = np.where(qd["n"] < args.min_n, f"n<{args.min_n} (tidak andal)", "")
    qd.to_csv(DATA_DIR / "05_quality_by_dimension.csv", index=False)

    print("\n=== Skor kualitas per dimensi (0-100, 50 = netral) ===")
    piv = qd.pivot(index="dimensi", columns="metode", values="skor").reindex(["(Semua ulasan)"] + all_dims)
    print(piv.round(1).to_string())
    print("\nJumlah ulasan per dimensi:")
    print(qd[qd["metode"] == args.primary].set_index("dimensi")["n"].reindex(["(Semua ulasan)"] + all_dims).to_string())

    plot_df = qd[(qd["dimensi"] != "(Semua ulasan)") & (qd["n"] >= args.min_n)]
    if not plot_df.empty:
        fig, ax = plt.subplots(figsize=(11, 4.8))
        sns.barplot(data=plot_df, x="dimensi", y="skor", hue="metode", order=[d for d in all_dims
                    if d in plot_df["dimensi"].values], ax=ax)
        ax.axhline(50, color="gray", ls="--", lw=1)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Skor kualitas (0-100)")
        ax.set_xlabel("")
        ax.set_title("Perceived quality per dimensi: perbandingan metode")
        plt.xticks(rotation=20)
        savefig("05_2_skor_per_dimensi.png")

    # ---------- Skor per aplikasi x dimensi (metode utama) ----------
    valid = df[df[pcol].isin(SENTIMENTS)]
    recs = []
    for app, g in valid.groupby("app_name"):
        for dim in all_dims:
            sub = g[g[f"dim_{dim}"] == 1]
            recs.append({"app_name": app, "dimensi": dim, **pqi_stats(sub, pcol)})
        sub = g[g["dim_info_any"] == 1]
        recs.append({"app_name": app, "dimensi": "Info Quality (gabungan)", **pqi_stats(sub, pcol)})
    qa = pd.DataFrame(recs)
    qa.to_csv(DATA_DIR / "05_quality_by_app_dimension.csv", index=False)

    heat = qa.pivot(index="app_name", columns="dimensi", values="skor")
    cnt = qa.pivot(index="app_name", columns="dimensi", values="n")
    heat = heat.where(cnt >= args.min_n)
    col_order = ["Info Quality (gabungan)"] + all_dims
    heat = heat[col_order].dropna(how="all")
    if not heat.empty:
        fig, ax = plt.subplots(figsize=(12, 0.4 * len(heat) + 2.5))
        sns.heatmap(heat, annot=True, fmt=".0f", cmap="RdYlGn", center=50, vmin=0, vmax=100,
                    cbar_kws={"label": "Skor (0-100)"}, linewidths=0.5, ax=ax)
        ax.set_ylabel("")
        ax.set_xlabel("")
        ax.set_title(f"Skor kualitas per aplikasi x dimensi ({args.primary}; sel dengan n<{args.min_n} dikosongkan)")
        plt.xticks(rotation=25, ha="right")
        savefig("05_3_heatmap_app_dimensi.png")

    # Peringkat aplikasi berdasarkan kualitas informasi (gabungan)
    rank = qa[(qa["dimensi"] == "Info Quality (gabungan)") & (qa["n"] >= args.min_n)].sort_values("skor")
    if not rank.empty:
        fig, ax = plt.subplots(figsize=(8, 0.35 * len(rank) + 1.5))
        colors = ["#D64545" if s < 50 else "#3FA34D" for s in rank["skor"]]
        ax.barh(rank["app_name"], rank["skor"], color=colors)
        ax.axvline(50, color="gray", ls="--", lw=1)
        for i, (s, n) in enumerate(zip(rank["skor"], rank["n"])):
            ax.text(s, i, f" {s:.0f} (n={n})", va="center", fontsize=8)
        ax.set_xlim(0, 105)
        ax.set_xlabel("Skor persepsi kualitas informasi (0-100)")
        ax.set_title("Peringkat aplikasi: persepsi kualitas informasi")
        savefig("05_4_peringkat_aplikasi.png")

    print(f"\nSelesai. Tabel di {DATA_DIR}, grafik di {FIG_DIR}.")


if __name__ == "__main__":
    main()
