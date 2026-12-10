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

Contoh:
    python 02_preprocessing.py
    python 02_preprocessing.py --gold-n 1000 --keep-gold
    python 02_preprocessing.py --expand-gold-only --gold-n 1000 --keep-gold
"""
import argparse
import re

import numpy as np
import pandas as pd

from common import (CLEAN_CSV, GOLD_CSV, GOLD_TEMPLATE_CSV, RAW_CSV, SEED, load_csv)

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


def _norm_label(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.capitalize()


def _is_labeled(series: pd.Series) -> pd.Series:
    return _norm_label(series).isin(["Positive", "Neutral", "Negative"])


def stratified_by_score(pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Ambil n ulasan terstratifikasi menurut rating (1-5).

    Rating tengah (2-4) sedikit diprioritaskan agar peluang netral lebih besar
    daripada sampling acak murni yang didominasi bintang 1 dan 5.
    """
    if n <= 0 or pool.empty:
        return pool.iloc[0:0].copy()
    if len(pool) <= n:
        return pool.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    work = pool.copy()
    if "score" not in work.columns:
        return work.sample(n=n, random_state=seed).reset_index(drop=True)

    work["score"] = pd.to_numeric(work["score"], errors="coerce")
    # Bobot: tingkatkan mid-rating relatif terhadap proporsi alami
    boost = {1: 0.7, 2: 1.6, 3: 2.0, 4: 1.6, 5: 0.7}
    counts = work["score"].value_counts(dropna=False)
    weights = {k: boost.get(int(k), 1.0) * int(v) for k, v in counts.items() if pd.notna(k)}
    total_w = sum(weights.values()) or 1.0
    target = {k: int(round(n * w / total_w)) for k, w in weights.items()}
    # Koreksi pembulatan agar jumlah tepat n
    while sum(target.values()) > n:
        k = max(target, key=target.get)
        target[k] -= 1
    while sum(target.values()) < n:
        # tambah ke strata yang masih punya sisa
        remain = {k: int(counts.get(k, 0)) - target.get(k, 0) for k in counts.index if pd.notna(k)}
        remain = {k: v for k, v in remain.items() if v > 0}
        if not remain:
            break
        k = max(remain, key=remain.get)
        target[k] = target.get(k, 0) + 1

    rng = np.random.RandomState(seed)
    parts = []
    for score, need in sorted(target.items(), key=lambda x: str(x[0])):
        sub = work[work["score"] == score]
        take = min(need, len(sub))
        if take > 0:
            parts.append(sub.sample(n=take, random_state=rng.randint(0, 10**9)))
    out = pd.concat(parts, ignore_index=True) if parts else work.iloc[0:0].copy()

    # Jika kurang (strata tipis), lengkapi acak dari sisa
    if len(out) < n:
        rest = work[~work["reviewId"].isin(out["reviewId"])]
        need = min(n - len(out), len(rest))
        if need:
            out = pd.concat([out, rest.sample(n=need, random_state=seed)], ignore_index=True)
    if len(out) > n:
        out = out.sample(n=n, random_state=seed).reset_index(drop=True)
    return out.reset_index(drop=True)


def build_gold_sample(df: pd.DataFrame, n_gold: int, keep_gold: bool) -> pd.DataFrame:
    """Bangun gold sample ukuran n_gold; pertahankan label lama jika --keep-gold."""
    n_gold = min(n_gold, len(df))
    cols_base = ["reviewId", "app_name", "content"]

    kept = pd.DataFrame(columns=cols_base + ["gold_sentiment"])
    if keep_gold and GOLD_CSV.exists():
        old = pd.read_csv(GOLD_CSV)
        if "gold_sentiment" not in old.columns:
            raise SystemExit(f"{GOLD_CSV} tidak punya kolom gold_sentiment")
        # Pertahankan baris yang sudah dilabeli (meski sebagian tidak ada di korpus baru)
        labeled = old[_is_labeled(old["gold_sentiment"])].copy()
        labeled["gold_sentiment"] = _norm_label(labeled["gold_sentiment"])
        kept = labeled
        print(f"Gold lama dipertahankan: {len(kept):,} berlabel "
              f"(di korpus bersih: {kept['reviewId'].isin(df['reviewId']).sum():,})")
    elif keep_gold:
        print(f"(--keep-gold diminta tetapi {GOLD_CSV.name} belum ada; sampling baru)")

    kept_ids = set(kept["reviewId"]) if len(kept) else set()
    need_new = max(0, n_gold - len(kept))
    pool = df[~df["reviewId"].isin(kept_ids)].copy()
    new = stratified_by_score(pool, need_new, SEED + 7)
    new = new[cols_base].copy()
    new["gold_sentiment"] = ""
    # Samakan kolom anotator jika gold lama punya kolom ekstra
    for c in kept.columns:
        if c not in new.columns:
            new[c] = ""

    gold = pd.concat([kept, new], ignore_index=True)
    # Jika kept > n_gold (seharusnya jarang), potong prioritas yang berlabel
    if len(gold) > n_gold:
        gold = gold.iloc[:n_gold].copy()

    # Template ringkas untuk anotasi (selalu 4 kolom inti + label)
    template = gold[cols_base + ["gold_sentiment"]].copy()
    template.to_csv(GOLD_TEMPLATE_CSV, index=False, encoding="utf-8-sig")

    print(f"\nTemplate gold ({len(template):,} ulasan): {GOLD_TEMPLATE_CSV}")
    # Tanpa --keep-gold, gold_sample.csv yang sudah berlabel tidak boleh tertimpa
    if not keep_gold:
        return gold
    gold.to_csv(GOLD_CSV, index=False, encoding="utf-8-sig")

    n_lab = int(_is_labeled(gold["gold_sentiment"]).sum())
    n_blank = len(gold) - n_lab
    print(f"Gold sample   ({len(gold):,} ulasan): {GOLD_CSV}")
    print(f"  sudah berlabel : {n_lab:,}")
    print(f"  masih kosong   : {n_blank:,}  <- isi Positive/Neutral/Negative")
    if n_blank:
        print("  Setelah label baru diisi, jalankan ulang evaluasi 03a/03b/05.")
    if len(new) and "score" in df.columns:
        joined = new.merge(df[["reviewId", "score"]], on="reviewId", how="left")
        print("  Sebaran rating sampel baru:")
        print(joined["score"].value_counts().sort_index().to_string())
    return gold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-n", type=int, default=300,
                        help="ukuran gold sample / template (default 300; paper lanjutan: 1000)")
    parser.add_argument("--keep-gold", action="store_true",
                        help="pertahankan baris gold_sample.csv yang sudah dilabeli, lalu tambah sampel baru")
    parser.add_argument("--expand-gold-only", action="store_true",
                        help="jangan scrape/bersihkan ulang; perluas gold dari 02_clean_reviews.csv yang ada")
    args, _ = parser.parse_known_args()

    if args.expand_gold_only:
        df = load_csv(CLEAN_CSV, "python 02_preprocessing.py")
        print(f"Mode expand-gold-only | korpus bersih: {len(df):,} | target gold: {args.gold_n}")
        build_gold_sample(df, args.gold_n, keep_gold=args.keep_gold)
        return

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

    # 5) Template + gold sample
    build_gold_sample(df, args.gold_n, keep_gold=args.keep_gold)


if __name__ == "__main__":
    main()

