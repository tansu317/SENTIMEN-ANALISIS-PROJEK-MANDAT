# -*- coding: utf-8 -*-
"""
01 - DATA COLLECTION
Scraping rating, teks, dan tanggal ulasan aplikasi mobile pemerintah dari Google Play Store.
Luaran: data/01_raw_reviews.csv (dataset ulasan mentah)

Contoh pemakaian:
    python 01_data_collection.py --count 500                # semua aplikasi, 500 ulasan/app
    python 01_data_collection.py --count 1000 --apps 1 4 9  # hanya app nomor 1, 4, 9
Di Colab:
    !pip install google-play-scraper
    %run 01_data_collection.py --count 500
"""
import argparse
import time

import pandas as pd
from google_play_scraper import Sort, reviews as play_reviews

from common import RAW_CSV

# Daftar aplikasi pemerintah (id_play dari URL Google Play: ...?id=<id_play>)
APPS = [
    {"name": "SATUSEHAT - PeduliLindungi", "id_play": "com.telkom.tracencare"},
    {"name": "JAKI - Jakarta Kini", "id_play": "id.go.jakarta.smartcity.jaki"},
    {"name": "Identitas Kependudukan Digital", "id_play": "gov.dukcapil.mobile_id"},
    {"name": "M-Paspor", "id_play": "id.go.imigrasi.paspor_online"},
    {"name": "Jamsostek Mobile - BPJSTKU", "id_play": "com.bpjstku"},
    {"name": "MyASN BKN", "id_play": "com.nudi.bkn.sapk"},
    {"name": "SiCantik Cloud", "id_play": "id.go.perizinan.sicantikcloud"},
    {"name": "Mobile JKN", "id_play": "app.bpjs.mobile"},
    {"name": "Cek Bansos - Kemensos", "id_play": "id.go.kemensos.pelaporan"},
    {"name": "PLN Mobile", "id_play": "com.icon.pln123"},
    {"name": "MyPertamina", "id_play": "com.dafturn.mypertamina"},
    {"name": "Pegadaian Digital", "id_play": "com.pegadaiandigital"},
    {"name": "Digital Korlantas POLRI", "id_play": "id.qoin.korlantas.user"},
    {"name": "SIGNAL - Samsat Digital Nasional", "id_play": "app.signal.id"},
    {"name": "POLRI PRESISI", "id_play": "superapps.polri.presisi.presisi"},
    {"name": "Mobile JKN Faskes - BPJS Kesehatan", "id_play": "app.bpjs.mobilefaskes"},
    {"name": "OSS Indonesia - Kementrian Investasi", "id_play": "id.go.oss"},
    {"name": "Info BMKG", "id_play": "com.Info_BMKG"},
    {"name": "Sentuh Tanahku - Kementrian ATR-BPR", "id_play": "id.go.bpn.sentuh"},
    {"name": "JDIH Kemensos", "id_play": "id.go.kemensos.jdih.jdih_kemensos_f"},
    {"name": "LMS Kemendes", "id_play": "com.mid.lmskemendes"},
    {"name": "Internal POLRI Presisi", "id_play": "superapps.polri.internal.presisi"},
    {"name": "Pemutakhiran PK - BKKBN", "id_play": "com.yosicsa.pemutakhiranpk"},
    {"name": "SIKS Mobile", "id_play": "id.go.kemensos.sagismobile"},
    {"name": "M-Pajak", "id_play": "id.go.pajak.djp"},
    {"name": "iPusnas", "id_play": "mam.reader.ipusnas"},
    {"name": "SIMPKB", "id_play": "id.simpkb.app"},
    {"name": "Jaga - KPK", "id_play": "id.or.checkmy"},
    {"name": "Satudikti - Kemdikbud", "id_play": "id.satudikti.app"},
    {"name": "IDENTIK PKH Kementan - Peruri", "id_play": "com.solusibejo.hiternak"},
    {"name": "BPKH Apps", "id_play": "id.go.bpkh.nmva"},
    {"name": "AK23 Online by Pusinafis POLRI", "id_play": "com.ak23.online"},
    {"name": "GTK Kemenag", "id_play": "id.siap.ptk"},
]


def scrape_app(app: dict, num_reviews: int) -> list:
    """Ambil ulasan terbaru satu aplikasi (bahasa & negara: Indonesia)."""
    rows = []
    try:
        result, _ = play_reviews(
            app["id_play"], lang="id", country="id",
            sort=Sort.NEWEST, count=num_reviews,
        )
    except Exception as e:  # app dihapus / id salah / rate limit
        print(f"  [ERROR] {app['name']}: {e}")
        return rows

    for r in result:
        rows.append({
            "reviewId": r.get("reviewId"),
            "app_name": app["name"],
            "id_play": app["id_play"],
            "store": "Google Play Store",
            "userName": r.get("userName"),
            "score": r.get("score"),
            "content": r.get("content"),
            "at": r["at"].strftime("%Y-%m-%d %H:%M:%S") if r.get("at") else None,
            "appVersion": r.get("appVersion"),
            "thumbsUpCount": r.get("thumbsUpCount"),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=500, help="jumlah ulasan per aplikasi")
    parser.add_argument("--apps", type=int, nargs="*", default=None,
                        help="nomor aplikasi (mulai 1) yang diambil; default semua")
    parser.add_argument("--append", action="store_true",
                        help="gabungkan dengan file raw yang sudah ada")
    args, _ = parser.parse_known_args()  # parse_known_args supaya aman di Colab

    idx = range(len(APPS)) if not args.apps else [i - 1 for i in args.apps if 1 <= i <= len(APPS)]

    all_rows = []
    for i in idx:
        app = APPS[i]
        print(f"[{i + 1}/{len(APPS)}] Mengambil {args.count} ulasan: {app['name']} ({app['id_play']})")
        rows = scrape_app(app, args.count)
        print(f"  -> {len(rows)} ulasan")
        all_rows.extend(rows)
        time.sleep(1)  # jeda sopan agar tidak terkena rate limit

    df = pd.DataFrame(all_rows)
    if args.append and RAW_CSV.exists():
        df = pd.concat([pd.read_csv(RAW_CSV), df], ignore_index=True)

    df = df.drop_duplicates(subset="reviewId").reset_index(drop=True)
    df.to_csv(RAW_CSV, index=False, encoding="utf-8-sig")

    print(f"\nTotal ulasan mentah: {len(df):,}  -> {RAW_CSV}")
    print(df.groupby("app_name").size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
