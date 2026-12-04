# -*- coding: utf-8 -*-
"""
03a - SENTIMENT CLASSIFICATION (Machine Learning, supervised): IndoBERT
Klasifikasi Positive / Neutral / Negative memakai model IndoBERT yang sudah
di-fine-tune untuk sentimen bahasa Indonesia (inferensi, tanpa training ulang).

Luaran : data/03a_sentiment_indobert.csv
         figures/03a_indobert_*.png

Catatan:
- Model default : mdhugol/indonesia-bert-sentiment-classification
  Urutan label menurut model card: LABEL_0=positive, LABEL_1=neutral, LABEL_2=negative.
  Periksa kembali model card di Hugging Face jika Anda mengganti model.
- Jika data/gold_sample.csv ada, akurasi & macro-F1 dihitung terhadap label manual.

Di Colab:
    !pip install transformers torch tqdm seaborn
    %run 03a_sentiment_indobert.py --batch-size 64
"""
import argparse

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import (CLEAN_CSV, INDOBERT_CSV, SEED, SENTIMENTS, evaluate_against_gold,
                    load_csv, plot_sentiment_overview, plt, savefig)

MODEL_NAME = "mdhugol/indonesia-bert-sentiment-classification"
LABEL_ORDER = ["Positive", "Neutral", "Negative"]  # index 0, 1, 2 pada output model


@torch.no_grad()
def predict_proba(texts, tokenizer, model, device, batch_size=32, max_len=128):
    model.eval()
    out = []
    for i in tqdm(range(0, len(texts), batch_size), desc="IndoBERT inference"):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_len,
                        return_tensors="pt").to(device)
        logits = model(**enc).logits
        out.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None, help="batasi jumlah ulasan (uji coba)")
    args, _ = parser.parse_known_args()

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df = load_csv(CLEAN_CSV, "python 02_preprocessing.py")
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=SEED).reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device)

    texts = df["text_clean"].fillna("").tolist()
    probs = predict_proba(texts, tokenizer, model, device, args.batch_size, args.max_len)

    df["prob_positive"] = probs[:, 0]
    df["prob_neutral"] = probs[:, 1]
    df["prob_negative"] = probs[:, 2]
    df["sentiment_indobert"] = [LABEL_ORDER[i] for i in probs.argmax(axis=1)]
    df["conf_indobert"] = probs.max(axis=1)

    df.to_csv(INDOBERT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nDisimpan: {INDOBERT_CSV}")
    print(df["sentiment_indobert"].value_counts(normalize=True).mul(100).round(1).to_string())

    # ---------------- Visualisasi ----------------
    prefix = "03a_indobert"
    plot_sentiment_overview(df, "sentiment_indobert", "IndoBERT", prefix)

    # Distribusi confidence model per kelas prediksi
    fig, ax = plt.subplots(figsize=(8, 4))
    for s, color in zip(SENTIMENTS, ["#3FA34D", "#9AA5B8", "#D64545"]):
        ax.hist(df.loc[df["sentiment_indobert"] == s, "conf_indobert"], bins=30,
                alpha=0.6, label=s, color=color)
    ax.set_xlabel("Confidence (probabilitas kelas prediksi)")
    ax.set_ylabel("Jumlah ulasan")
    ax.set_title("IndoBERT: sebaran confidence")
    ax.legend()
    savefig(f"{prefix}_6_confidence.png")

    # Perbandingan dengan rating bintang (hanya untuk sanity check, BUKAN label)
    if "score" in df.columns:
        ct = pd.crosstab(df["score"], df["sentiment_indobert"], normalize="index")
        ct = ct.reindex(columns=SENTIMENTS, fill_value=0) * 100
        ax = ct.plot(kind="bar", stacked=True, figsize=(7, 4),
                     color=["#3FA34D", "#9AA5B8", "#D64545"])
        ax.set_xlabel("Rating bintang")
        ax.set_ylabel("% ulasan")
        ax.set_title("Sanity check: sentimen IndoBERT vs rating")
        ax.legend(title="", loc="upper right")
        plt.xticks(rotation=0)
        savefig(f"{prefix}_7_vs_rating.png")

    evaluate_against_gold(df, "sentiment_indobert", "IndoBERT", prefix)


if __name__ == "__main__":
    main()
