# -*- coding: utf-8 -*-
"""
03b - SENTIMENT CLASSIFICATION (Machine Learning, unsupervised)
  (1) K-Means (k=3) pada TF-IDF + SVD  -> klaster ulasan
      Klaster diberi nama sentimen memakai skor leksikon polaritas:
      klaster dengan rata-rata skor terendah = Negative, tertinggi = Positive, tengah = Neutral.
      (Rating bintang TIDAK dipakai untuk melabeli; hanya ditampilkan sebagai profil klaster.)
  (2) LDA topic modeling -> tema/isu tersembunyi (login, OTP, server, dst.)

Luaran : data/03b_sentiment_unsup.csv
         figures/03b_unsup_*.png

Catatan: hasil unsupervised perlu validasi manual (lihat slide: "interpretasi hasil
unsupervised bisa ambigu"), karena itu evaluasi terhadap gold sample disertakan.

Di Colab:
    !pip install scikit-learn seaborn
    %run 03b_sentiment_unsup.py --topics 8
"""
import argparse
import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from common import (CLEAN_CSV, SEED, SENT_COLORS, SENTIMENTS, STOPWORDS, UNSUP_CSV,
                    evaluate_against_gold, load_csv, plot_sentiment_overview, plt, savefig)

# Leksikon polaritas ringkas bahasa Indonesia (perluas sesuai kebutuhan)
POS_WORDS = {
    "bagus", "baik", "mantap", "membantu", "bantu", "mudah", "cepat", "puas", "keren",
    "lancar", "sukses", "terbaik", "bermanfaat", "memudahkan", "praktis", "rekomendasi",
    "recommended", "suka", "senang", "top", "ok", "good", "nice", "helpful", "makasih",
    "terimakasih", "jelas", "aman", "simpel", "sip", "worth", "lengkap", "informatif",
}
NEG_WORDS = {
    "buruk", "jelek", "error", "gagal", "lemot", "lambat", "susah", "sulit", "ribet",
    "bug", "rusak", "parah", "payah", "kecewa", "mengecewakan", "bingung", "teraneh",
    "aneh", "goblok", "tolol", "sampah", "lag", "crash", "hilang", "salah", "masalah",
    "ampas", "bobrok", "menyusahkan", "mengganggu", "lama", "mati", "down", "buruknya",
}
NEGATORS = {"tidak", "bukan", "belum", "kurang", "jangan"}
NEG_PHRASES = re.compile(r"tidak (?:bisa|dapat|berfungsi|muncul|masuk|jalan|ada|terkirim)")


def lexicon_score(text: str) -> int:
    """Skor polaritas sederhana dengan penanganan negasi satu kata."""
    toks = text.split()
    score = 0
    for i, t in enumerate(toks):
        negated = i > 0 and toks[i - 1] in NEGATORS
        if t in POS_WORDS:
            score += -1 if negated else 1
        elif t in NEG_WORDS:
            score += 1 if negated else -1
    score -= len(NEG_PHRASES.findall(text))
    return score


def top_terms_from_centroid(X, mask, feature_names, n=10):
    mean_vec = np.asarray(X[mask].mean(axis=0)).ravel()
    return [feature_names[i] for i in mean_vec.argsort()[::-1][:n]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topics", type=int, default=8, help="jumlah topik LDA")
    parser.add_argument("--svd", type=int, default=100, help="dimensi SVD sebelum K-Means")
    args, _ = parser.parse_known_args()

    df = load_csv(CLEAN_CSV, "python 02_preprocessing.py")
    texts = df["text_clean"].fillna("")
    stop = sorted(STOPWORDS)

    # ================= (1) K-Means pada TF-IDF =================
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.9, stop_words=stop)
    X = tfidf.fit_transform(texts)
    features = np.array(tfidf.get_feature_names_out())
    print(f"TF-IDF: {X.shape[0]:,} ulasan x {X.shape[1]:,} fitur")

    n_comp = min(args.svd, X.shape[1] - 1)
    Z = normalize(TruncatedSVD(n_components=n_comp, random_state=SEED).fit_transform(X))

    # Silhouette untuk k = 2..8 (informasi pemilihan k; sentimen tetap memakai k=3)
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(Z), size=min(4000, len(Z)), replace=False)
    ks, sils = list(range(2, 9)), []
    for k in ks:
        lab = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit_predict(Z)
        sils.append(silhouette_score(Z[idx], lab[idx]))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(ks, sils, marker="o")
    ax.set_xlabel("k")
    ax.set_ylabel("Silhouette")
    ax.set_title("K-Means: silhouette vs jumlah klaster")
    savefig("03b_unsup_0_silhouette.png")

    km = KMeans(n_clusters=3, n_init=10, random_state=SEED)
    df["cluster_id"] = km.fit_predict(Z)
    df["lexicon_score"] = texts.apply(lexicon_score)

    # Penamaan klaster -> sentimen berdasarkan rata-rata skor leksikon
    means = df.groupby("cluster_id")["lexicon_score"].mean().sort_values()
    mapping = dict(zip(means.index, ["Negative", "Neutral", "Positive"]))
    df["sentiment_unsup"] = df["cluster_id"].map(mapping)

    print("\n=== Profil klaster K-Means ===")
    for cid, name in mapping.items():
        mask = (df["cluster_id"] == cid).values
        terms = ", ".join(top_terms_from_centroid(X, mask, features))
        extra = f" | rata2 rating={df.loc[mask, 'score'].mean():.2f}" if "score" in df.columns else ""
        print(f"[cluster {cid} -> {name}] n={mask.sum():,} | skor leksikon={means[cid]:+.2f}{extra}")
        print(f"   istilah teratas: {terms}")

    # Scatter 2D (SVD komponen 1-2) pada sampel
    samp = rng.choice(len(Z), size=min(3000, len(Z)), replace=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    for s in SENTIMENTS:
        m = df["sentiment_unsup"].values[samp] == s
        ax.scatter(Z[samp][m, 0], Z[samp][m, 1], s=8, alpha=0.5, label=s, color=SENT_COLORS[s])
    ax.set_xlabel("SVD-1")
    ax.set_ylabel("SVD-2")
    ax.set_title("Sebaran klaster ulasan (sampel)")
    ax.legend(markerscale=2)
    savefig("03b_unsup_1_scatter.png")

    # ================= (2) LDA topic modeling =================
    cv = CountVectorizer(min_df=5, max_df=0.9, stop_words=stop)
    C = cv.fit_transform(texts)
    cv_features = np.array(cv.get_feature_names_out())
    lda = LatentDirichletAllocation(n_components=args.topics, learning_method="online",
                                    max_iter=20, random_state=SEED)
    doc_topic = lda.fit_transform(C)
    df["lda_topic"] = doc_topic.argmax(axis=1)
    print(f"\nLDA perplexity: {lda.perplexity(C):.1f}")

    ncols = 4
    nrows = int(np.ceil(args.topics / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = np.array(axes).reshape(-1)
    print("\n=== Topik LDA (kata teratas) ===")
    for t, comp in enumerate(lda.components_):
        top_idx = comp.argsort()[::-1][:10]
        words = cv_features[top_idx]
        print(f"Topik {t}: {', '.join(words)}")
        axes[t].barh(words[::-1], comp[top_idx][::-1], color="#2F6DB5")
        axes[t].set_title(f"Topik {t}", fontsize=10)
        axes[t].tick_params(labelsize=8)
    for ax in axes[args.topics:]:
        ax.axis("off")
    fig.suptitle("LDA: kata teratas per topik", fontsize=13, fontweight="bold")
    savefig("03b_unsup_2_lda_topik.png")

    # Komposisi sentimen per topik
    ct = pd.crosstab(df["lda_topic"], df["sentiment_unsup"]).reindex(columns=SENTIMENTS, fill_value=0)
    share = ct.div(ct.sum(axis=1), axis=0) * 100
    ax = share.plot(kind="bar", stacked=True, color=[SENT_COLORS[s] for s in SENTIMENTS],
                    figsize=(8, 4))
    ax.set_xlabel("Topik LDA")
    ax.set_ylabel("% ulasan")
    ax.set_title("Komposisi sentimen (K-Means) per topik LDA")
    ax.legend(title="", loc="upper right", ncol=3)
    plt.xticks(rotation=0)
    savefig("03b_unsup_3_topik_vs_sentimen.png")

    # ================= Simpan & visualisasi umum =================
    df.to_csv(UNSUP_CSV, index=False, encoding="utf-8-sig")
    print(f"\nDisimpan: {UNSUP_CSV}")
    plot_sentiment_overview(df, "sentiment_unsup", "Unsupervised (K-Means)", "03b_unsup")
    evaluate_against_gold(df, "sentiment_unsup", "Unsupervised (K-Means)", "03b_unsup")


if __name__ == "__main__":
    main()
