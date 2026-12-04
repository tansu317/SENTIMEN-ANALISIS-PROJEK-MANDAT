# -*- coding: utf-8 -*-
"""
02 - PREPROCESSING
Cleaning, deduplikasi, dan normalisasi teks (regex).
Luaran: data/02_clean_reviews.csv (korpus ulasan bersih)

Kolom teks yang dihasilkan:
  content     : teks asli
  text_light  : dibersihkan ringan (URL/emoji/karakter aneh dibuang, huruf besar-kecil dipertahankan)
                -> dipakai untuk LLM (konteks & nuansa lebih terjaga)
  text_clean  : lowercase + normalisasi slang + huruf berulang diringkas
                -> dipakai untuk IndoBERT, K-Means/LDA, dan ekstraksi isu

Juga membuat template gold sample (02_gold_template.csv) untuk pelabelan manual,
supaya evaluasi model memakai label tervalidasi, bukan diturunkan dari rating.
"""
import re

import pandas as pd

from common import (CLEAN_CSV, GOLD_TEMPLATE_CSV, RAW_CSV, SEED, load_csv)

# Normalisasi slang / singkatan yang umum di ulasan Play Store Indonesia
SLANG = {
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "tdk": "tidak", "g": "tidak", "tak": "tidak",
    "bgt": "banget", "bngt": "banget", "banget": "banget",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "krn": "karena", "karna": "karena",
    "udh": "sudah", "udah": "sudah", "sdh": "sudah", "sy": "saya", "tp": "tapi",
    "jd": "jadi", "aja": "saja", "lg": "lagi", "blm": "belum", "blum": "belum",
    "trs": "terus", "dr": "dari", "utk": "untuk", "bs": "bisa", "bsa": "bisa",
    "eror": "error", "erorr": "error", "ngelag": "lag", "lemotnya": "lemot",
    "mantul": "mantap", "mantab": "mantap", "oke": "ok", "okey": "ok",
    "hp": "ponsel", "wa": "whatsapp", "dpt": "dapat", "skrg": "sekarang",
    "sdangkan": "sedangkan", "tlg": "tolong", "pls": "tolong", "plis": "tolong",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200d]+")


def light_clean(text) -> str:
    """Pembersihan ringan: buang URL, emoji, karakter kontrol & simbol aneh."""
    text = str(text)
    text = URL_RE.sub(" ", text)
    text = EMOJI_RE.sub(" ", text)
    text = re.sub(r"[\x00-\x1F\x7F]", " ", text)
    text = re.sub(r"[^\w\s.,!?'\"\-:;]", " ", text)
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    text = re.sub(r"([.,!?])(?=[^\s.,!?])", r"\1 ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize(text: str) -> str:
    """Lowercase, ringkas huruf berulang, hapus tanda baca, normalisasi slang."""
    t = text.lower()
    t = re.sub(r"([a-z])\1{2,}", r"\1", t)   # bagusssss -> bagus
    t = re.sub(r"[^a-z0-9\s]", " ", t)       # buang tanda baca
    tokens = [SLANG.get(w, w) for w in t.split()]
    return " ".join(tokens)


def main():
    df = load_csv(RAW_CSV, "python 01_data_collection.py")
    n0 = len(df)

    # 1) Buang ulasan kosong
    df = df.dropna(subset=["content"]).copy()
    df = df[df["content"].astype(str).str.strip() != ""]

    # 2) Deduplikasi. Hanya duplikat ID ulasan & duplikat persis (app + user + teks) yang dibuang.
    #    Ulasan pendek yang sama dari user berbeda ("bagus") TIDAK dibuang agar distribusi sentimen tidak bias.
    df = df.drop_duplicates(subset="reviewId")
    df = df.drop_duplicates(subset=["app_name", "userName", "content"])

    # 3) Cleaning & normalisasi (regex)
    df["text_light"] = df["content"].apply(light_clean)
    df["text_clean"] = df["text_light"].apply(normalize)

    # 4) Buang yang kosong setelah pembersihan (mis. hanya emoji)
    df = df[df["text_clean"].str.len() > 0].copy()
    df["n_words"] = df["text_clean"].str.split().str.len()

    df = df.reset_index(drop=True)
    df.to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")

    print(f"Ulasan mentah : {n0:,}")
    print(f"Korpus bersih : {len(df):,}  (dibuang {n0 - len(df):,})")
    print(f"Median panjang: {df['n_words'].median():.0f} kata")
    print(f"Disimpan      : {CLEAN_CSV}")

    # 5) Template gold sample untuk pelabelan manual (evaluasi & validasi)
    n_gold = min(300, len(df))
    gold = df.sample(n=n_gold, random_state=SEED)[["reviewId", "app_name", "content"]].copy()
    gold["gold_sentiment"] = ""   # isi: Positive / Neutral / Negative
    gold.to_csv(GOLD_TEMPLATE_CSV, index=False, encoding="utf-8-sig")
    print(f"\nTemplate gold sample ({n_gold} ulasan): {GOLD_TEMPLATE_CSV}")
    print("Isi kolom 'gold_sentiment' secara manual (idealnya 2 anotator), "
          "lalu simpan sebagai data/gold_sample.csv")


if __name__ == "__main__":
    main()
