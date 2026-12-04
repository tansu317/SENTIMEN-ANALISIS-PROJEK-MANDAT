# -*- coding: utf-8 -*-
"""
common.py
Konfigurasi, konstanta, dan fungsi bantu yang dipakai bersama oleh semua tahap pipeline.

Alur penelitian (sesuai slide "Rancangan Penelitian: Tahapan dan Luaran"):
  01 Data Collection        -> data/01_raw_reviews.csv
  02 Preprocessing          -> data/02_clean_reviews.csv (+ template gold sample)
  03a Sentiment: IndoBERT   -> data/03a_sentiment_indobert.csv
  03b Sentiment: Unsupervised (K-Means + LDA) -> data/03b_sentiment_unsup.csv
  03c Sentiment: LLM (IBM Granite) -> data/03c_sentiment_llm.csv
  04 Issue / Aspect Extraction -> data/04_issues.csv
  05 Quality Mapping        -> data/05_*.csv + figures/
"""
import os
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

# Di Colab plot ditampilkan inline; di terminal biasa hanya disimpan sebagai PNG.
SHOW = "google.colab" in sys.modules or os.environ.get("SHOW_PLOTS") == "1"
if not SHOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score)

sns.set_theme(style="whitegrid")

# ----------------------------------------------------------------------------
# Path
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
# PIPELINE_DATA_DIR / PIPELINE_FIG_DIR memindahkan luaran putaran berikutnya
# (mis. data_2, figures_2) tanpa menimpa folder putaran pertama.
DATA_DIR = BASE_DIR / os.environ.get("PIPELINE_DATA_DIR", "data")
FIG_DIR = BASE_DIR / os.environ.get("PIPELINE_FIG_DIR", "figures")
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

RAW_CSV = DATA_DIR / "01_raw_reviews.csv"
CLEAN_CSV = DATA_DIR / "02_clean_reviews.csv"
GOLD_TEMPLATE_CSV = DATA_DIR / "02_gold_template.csv"   # diisi manual -> simpan sbg gold_sample.csv
GOLD_CSV = DATA_DIR / "gold_sample.csv"                 # kolom: reviewId, gold_sentiment
INDOBERT_CSV = DATA_DIR / "03a_sentiment_indobert.csv"
UNSUP_CSV = DATA_DIR / "03b_sentiment_unsup.csv"
LLM_CSV = DATA_DIR / "03c_sentiment_llm.csv"
LLM_CACHE = DATA_DIR / "03c_llm_cache.jsonl"
ISSUE_CSV = DATA_DIR / "04_issues.csv"

# ----------------------------------------------------------------------------
# Konstanta
# ----------------------------------------------------------------------------
SEED = 42
SENTIMENTS = ["Positive", "Neutral", "Negative"]
SENT_COLORS = {"Positive": "#3FA34D", "Neutral": "#9AA5B8", "Negative": "#D64545"}

# Dimensi kualitas informasi (Wang & Strong, 1996) dan dimensi kualitas layanan
INFO_DIMS = ["Accuracy", "Relevance", "Completeness", "Timeliness"]
SERVICE_DIMS = ["Reliability", "Performance", "Usability", "Security & Trust", "Support"]

# Stopword ringan. SENGAJA tidak memuat kata negasi (tidak, bukan, belum, kurang, tak)
# dan kata sentimen, karena itu justru informatif untuk analisis sentimen.
STOPWORDS = {
    "yang", "di", "dan", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "saya", "aku", "kami", "kita", "nya", "ada", "juga", "atau", "adalah", "akan",
    "dalam", "oleh", "agar", "supaya", "sebagai", "para", "aplikasi", "apk", "app",
    "aplikasinya", "the", "and", "to", "of", "ya", "sih", "deh", "dong", "kok", "lah",
    "saja", "pun", "mau", "kalau", "kalo", "jadi", "dapat", "sama", "lagi", "karena",
}


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def load_csv(path: Path, prev_step: str) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} tidak ditemukan. Jalankan dulu: {prev_step}")
    return pd.read_csv(path)


def savefig(name: str):
    out = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  [figure] {out}")
    if SHOW:
        plt.show()
    plt.close()


# ----------------------------------------------------------------------------
# Visualisasi sentimen (dipakai 03a, 03b, 03c)
# ----------------------------------------------------------------------------
def plot_sentiment_overview(df: pd.DataFrame, col: str, title: str, prefix: str):
    """4 grafik: distribusi, komposisi per aplikasi, tren bulanan, kata teratas."""
    d = df[df[col].isin(SENTIMENTS)].copy()
    if d.empty:
        print(f"  (tidak ada label valid pada kolom {col}, plot dilewati)")
        return

    # 1) Distribusi keseluruhan (bar + pie)
    counts = d[col].value_counts().reindex(SENTIMENTS).fillna(0)
    pct = counts / counts.sum() * 100
    colors = [SENT_COLORS[s] for s in SENTIMENTS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(SENTIMENTS, counts.values, color=colors)
    for i, (c, p) in enumerate(zip(counts.values, pct.values)):
        axes[0].text(i, c, f"{int(c):,}\n({p:.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylabel("Jumlah ulasan")
    axes[0].set_ylim(0, counts.max() * 1.2)
    axes[0].set_title("Distribusi sentimen")
    axes[1].pie(counts.values, labels=SENTIMENTS, colors=colors, autopct="%1.1f%%",
                startangle=90, counterclock=False)
    axes[1].set_title("Proporsi sentimen")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    savefig(f"{prefix}_1_distribusi.png")

    # 2) Komposisi sentimen per aplikasi (100% stacked)
    ct = pd.crosstab(d["app_name"], d[col]).reindex(columns=SENTIMENTS, fill_value=0)
    share = ct.div(ct.sum(axis=1), axis=0) * 100
    share = share.sort_values("Negative", ascending=True)
    ax = share.plot(kind="barh", stacked=True, color=colors,
                    figsize=(10, max(4, 0.32 * len(share))), width=0.8)
    ax.set_xlabel("% ulasan")
    ax.set_ylabel("")
    ax.set_title(f"{title}: komposisi sentimen per aplikasi")
    ax.legend(title="", loc="lower right", ncol=3)
    savefig(f"{prefix}_2_per_aplikasi.png")

    # 3) Tren bulanan (hanya bulan dengan >= 20 ulasan)
    if "at" in d.columns:
        d["month"] = pd.to_datetime(d["at"], errors="coerce").dt.to_period("M").dt.to_timestamp()
        m = pd.crosstab(d["month"], d[col]).reindex(columns=SENTIMENTS, fill_value=0)
        m = m[m.sum(axis=1) >= 20]
        if len(m) >= 2:
            ms = m.div(m.sum(axis=1), axis=0) * 100
            fig, ax = plt.subplots(figsize=(10, 4))
            for s in SENTIMENTS:
                ax.plot(ms.index, ms[s], marker="o", label=s, color=SENT_COLORS[s])
            ax.set_ylabel("% ulasan")
            ax.set_title(f"{title}: tren sentimen bulanan")
            ax.legend()
            savefig(f"{prefix}_3_tren_bulanan.png")

    # 4) Kata teratas per sentimen
    plot_top_words(d, col, title, prefix)


def plot_top_words(d: pd.DataFrame, col: str, title: str, prefix: str, n: int = 12):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, s in zip(axes, SENTIMENTS):
        texts = d.loc[d[col] == s, "text_clean"].dropna()
        cnt = Counter(w for t in texts for w in re.findall(r"[a-z]{3,}", t) if w not in STOPWORDS)
        top = cnt.most_common(n)[::-1]
        if top:
            ax.barh([w for w, _ in top], [c for _, c in top], color=SENT_COLORS[s])
        ax.set_title(f"{s} (n={len(texts):,})")
    fig.suptitle(f"{title}: kata paling sering per sentimen", fontsize=12, fontweight="bold")
    savefig(f"{prefix}_4_kata_teratas.png")


# ----------------------------------------------------------------------------
# Evaluasi terhadap gold sample (label manual, BUKAN diturunkan dari rating)
# ----------------------------------------------------------------------------
def evaluate_against_gold(df: pd.DataFrame, pred_col: str, name: str, prefix: str = None):
    if not GOLD_CSV.exists():
        print(f"  (evaluasi dilewati: {GOLD_CSV.name} belum ada. "
              f"Isi {GOLD_TEMPLATE_CSV.name} lalu simpan sebagai {GOLD_CSV.name})")
        return None
    gold = pd.read_csv(GOLD_CSV)[["reviewId", "gold_sentiment"]].dropna()
    gold["gold_sentiment"] = gold["gold_sentiment"].astype(str).str.strip().str.capitalize()
    m = df[["reviewId", pred_col]].merge(gold, on="reviewId")
    m = m[m[pred_col].isin(SENTIMENTS) & m["gold_sentiment"].isin(SENTIMENTS)]
    if m.empty:
        print("  (tidak ada irisan antara gold sample dan prediksi)")
        return None

    print(f"\n=== Evaluasi {name} terhadap gold sample (n={len(m)}) ===")
    print(classification_report(m["gold_sentiment"], m[pred_col], labels=SENTIMENTS, zero_division=0))

    cm = confusion_matrix(m["gold_sentiment"], m[pred_col], labels=SENTIMENTS)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=SENTIMENTS,
                yticklabels=SENTIMENTS, ax=ax)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Gold (manual)")
    ax.set_title(f"Confusion matrix: {name}")
    if prefix:
        savefig(f"{prefix}_5_confusion_matrix.png")
    else:
        plt.close()

    return {
        "method": name,
        "n_gold": len(m),
        "accuracy": accuracy_score(m["gold_sentiment"], m[pred_col]),
        "macro_f1": f1_score(m["gold_sentiment"], m[pred_col], average="macro",
                             labels=SENTIMENTS, zero_division=0),
    }
