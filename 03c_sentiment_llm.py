# -*- coding: utf-8 -*-
"""
03c - SENTIMENT CLASSIFICATION (AI Classification / LLM)
Zero-/few-shot prompting memakai IBM Granite 3.3 8B Instruct via Replicate
(mengikuti setup pada kode capstone sebelumnya), dengan perbaikan:
  - diproses per batch (default 20 ulasan/prompt) agar tidak melebihi batas token
  - keluaran JSON agar mudah di-parse (bukan teks bebas)
  - cache per batch (resume otomatis jika terputus) -> data/03c_llm_cache.jsonl
  - label APK sama seperti sebelumnya + 'Data/Informasi' sesuai fokus penelitian

Luaran : data/03c_sentiment_llm.csv  (kolom: sentiment_llm, apk_label_llm)
         figures/03c_llm_*.png

Di Colab:
    !pip install langchain_community replicate
    # simpan token di Secrets Colab dengan nama 'api_token' (seperti kode sebelumnya)
    %run 03c_sentiment_llm.py --limit 200      # uji coba dulu, biaya API kecil
    %run 03c_sentiment_llm.py                  # seluruh korpus
Di terminal:
    export REPLICATE_API_TOKEN=r8_xxx
"""
import argparse
import json
import os
import re
import time

import pandas as pd
from langchain_community.llms import Replicate

from common import (CLEAN_CSV, LLM_CACHE, LLM_CSV, SEED, SENTIMENTS, evaluate_against_gold,
                    load_csv, plot_sentiment_overview)

MODEL = "ibm-granite/granite-3.3-8b-instruct"
APK_LABELS = ["Bug", "Error", "Login", "Layout", "Kode OTP",
              "Menutup/Keluar Sendiri", "Data/Informasi", "Tidak Ada"]


def get_token() -> str:
    tok = os.environ.get("REPLICATE_API_TOKEN")
    if tok:
        return tok
    try:  # Google Colab Secrets
        from google.colab import userdata
        tok = userdata.get("api_token")
        os.environ["REPLICATE_API_TOKEN"] = tok
        return tok
    except Exception:
        raise RuntimeError("Set REPLICATE_API_TOKEN (env) atau secret 'api_token' di Colab.")


def build_prompt(batch):
    """batch: list of (no, teks)."""
    lines = "\n".join(f'{no}. {txt[:300]}' for no, txt in batch)
    return f"""
Tugas: klasifikasikan setiap ulasan aplikasi pemerintah Indonesia berikut.

Kriteria:
1. "sentimen": Positive, Neutral, atau Negative.
2. "label_apk": pilih SATU dari: {", ".join(APK_LABELS)}.
   - Bug / Error: aplikasi rusak, fitur tidak berfungsi, gagal, muncul pesan error
   - Login: gagal masuk, daftar, verifikasi akun/wajah
   - Layout: tampilan, navigasi, antarmuka membingungkan
   - Kode OTP: OTP/kode verifikasi tidak masuk
   - Menutup/Keluar Sendiri: aplikasi crash atau menutup sendiri
   - Data/Informasi: data/informasi salah, tidak lengkap, tidak diperbarui, tidak muncul, atau tidak jelas
   - Tidak Ada: tidak menyebut masalah teknis/informasi
3. Kata 'teraneh', 'aneh', 'goblok', atau 'tolol' = otomatis Negative.

Contoh:
Ulasan: "data saya tidak sesuai dan belum diperbarui sudah sebulan"
Jawaban: {{"no": 1, "sentimen": "Negative", "label_apk": "Data/Informasi"}}
Ulasan: "mantap, mudah dipakai dan informasinya jelas"
Jawaban: {{"no": 2, "sentimen": "Positive", "label_apk": "Tidak Ada"}}

Ulasan yang harus diklasifikasi:
{lines}

Keluarkan HANYA sebuah JSON array, satu objek per ulasan, tanpa penjelasan lain:
[{{"no": <nomor>, "sentimen": "...", "label_apk": "..."}}, ...]
""".strip()


def parse_response(text: str):
    """Ambil JSON array dari respons LLM; fallback ke objek-objek {..} satu per satu."""
    items = []
    m = re.search(r"\[.*\]", text, flags=re.S)
    if m:
        try:
            items = json.loads(m.group(0))
        except json.JSONDecodeError:
            items = []
    if not items:
        for obj in re.findall(r"\{[^{}]*\}", text):
            try:
                items.append(json.loads(obj))
            except json.JSONDecodeError:
                continue

    parsed = {}
    for it in items:
        try:
            no = int(it["no"])
        except (KeyError, ValueError, TypeError):
            continue
        sent = str(it.get("sentimen", "")).strip().capitalize()
        sent = sent if sent in SENTIMENTS else "Unparsed"
        apk = str(it.get("label_apk", "")).strip()
        apk = next((a for a in APK_LABELS if a.lower() == apk.lower()), "Tidak Ada")
        parsed[no] = (sent, apk)
    return parsed


def load_cache() -> dict:
    cache = {}
    if LLM_CACHE.exists():
        with open(LLM_CACHE, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                cache[r["reviewId"]] = (r["sentimen"], r["label_apk"])
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None, help="batasi jumlah ulasan (uji coba)")
    parser.add_argument("--retries", type=int, default=3)
    args, _ = parser.parse_known_args()

    token = get_token()
    llm = Replicate(
        model=args.model,
        replicate_api_token=token,
        model_kwargs={"top_p": 0.7, "top_k": 10, "temperature": 0,
                      "max_tokens": 2048, "repetition_penalty": 1.2},
    )

    df = load_csv(CLEAN_CSV, "python 02_preprocessing.py")
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=SEED).reset_index(drop=True)

    cache = load_cache()
    todo = df[~df["reviewId"].isin(cache)].reset_index(drop=True)
    print(f"Total {len(df):,} ulasan | sudah di-cache {len(df) - len(todo):,} | diproses {len(todo):,}")

    with open(LLM_CACHE, "a", encoding="utf-8") as fcache:
        for start in range(0, len(todo), args.batch_size):
            chunk = todo.iloc[start:start + args.batch_size]
            batch = [(i + 1, t) for i, t in enumerate(chunk["text_light"].fillna(""))]
            prompt = build_prompt(batch)

            parsed = {}
            for attempt in range(1, args.retries + 1):
                try:
                    parsed = parse_response(llm.invoke(prompt))
                    if len(parsed) >= len(batch) * 0.8:   # cukup lengkap
                        break
                except Exception as e:
                    print(f"  [retry {attempt}] {e}")
                time.sleep(2 * attempt)

            for i, rid in enumerate(chunk["reviewId"], start=1):
                sent, apk = parsed.get(i, ("Unparsed", "Tidak Ada"))
                rec = {"reviewId": rid, "sentimen": sent, "label_apk": apk}
                cache[rid] = (sent, apk)
                fcache.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fcache.flush()
            print(f"  batch {start // args.batch_size + 1} "
                  f"({min(start + args.batch_size, len(todo))}/{len(todo)}) selesai "
                  f"| ter-parse {len(parsed)}/{len(batch)}")

    df["sentiment_llm"] = df["reviewId"].map(lambda r: cache.get(r, ("Unparsed", "Tidak Ada"))[0])
    df["apk_label_llm"] = df["reviewId"].map(lambda r: cache.get(r, ("Unparsed", "Tidak Ada"))[1])
    df.to_csv(LLM_CSV, index=False, encoding="utf-8-sig")

    n_bad = (df["sentiment_llm"] == "Unparsed").sum()
    print(f"\nDisimpan: {LLM_CSV}  | tidak ter-parse: {n_bad} ({n_bad / len(df):.1%})")
    print(df["sentiment_llm"].value_counts().to_string())

    plot_sentiment_overview(df, "sentiment_llm", "LLM (IBM Granite)", "03c_llm")
    evaluate_against_gold(df, "sentiment_llm", "LLM (IBM Granite)", "03c_llm")


if __name__ == "__main__":
    main()
