# -*- coding: utf-8 -*-
"""
04 - ISSUE / ASPECT EXTRACTION
Ekstraksi isu utama dari ulasan (APK label) dan penandaan dimensi kualitas.
Pendekatan: kamus aspek berbasis regex (multi-label) pada text_clean.

PENTING (desain):
- Kamus dimensi informasi (Accuracy, Relevance, Completeness, Timeliness) sengaja
  berisi kata ASPEK yang netral polaritas (mis. "update", "lengkap", "akurat"),
  bukan frasa negatif. Polaritas datang dari sentimen di tahap 03. Jika kamus berisi
  frasa negatif, skor dimensi otomatis rendah (circular).
- Dimensi informasi hanya ditandai bila ulasan juga menyebut konteks data/informasi,
  agar "aplikasinya sudah update" (versi aplikasi) tidak dihitung sebagai ketepatan
  waktu informasi.
- Ini pendekatan kamus: validasi presisi/recall pada gold sample sangat dianjurkan.

Luaran : data/04_issues.csv  (kolom issue_*, dim_*, issue_primary, issue_labels)
         figures/04_issue_*.png
"""
import re

import pandas as pd
import seaborn as sns

from common import (CLEAN_CSV, INFO_DIMS, ISSUE_CSV, SERVICE_DIMS, load_csv, plt, savefig)

# ---------------- Kamus isu APK (label) ----------------
ISSUE_RULES = {
    "Login": [r"\blogin\b", r"\blog in\b", r"\bsign in\b", r"tidak (?:bisa|dapat|mau) masuk",
              r"gagal masuk", r"\bregistrasi\b", r"\bdaftar\b", r"verifikasi (?:wajah|muka)",
              r"\bliveness\b", r"\bakun\b"],
    "Kode OTP": [r"\botp\b", r"kode verifikasi", r"\bsms\b",
                 r"kode (?:tidak|belum) (?:masuk|terkirim|muncul)"],
    "Bug": [r"\bbug\b", r"\bglitch\b", r"tidak berfungsi",
            r"fitur (?:tidak|belum) (?:berfungsi|jalan|bisa)"],
    "Error": [r"\berror\b", r"\bgagal\b", r"terjadi kesalahan", r"\bgangguan\b", r"\bmaintenance\b"],
    "Menutup/Keluar Sendiri": [r"keluar sendiri", r"menutup sendiri", r"tertutup sendiri",
                               r"\bcrash\b", r"force close", r"sering keluar", r"langsung keluar",
                               r"berhenti sendiri"],
    "Layout/UI": [r"\btampilan\b", r"\blayout\b", r"\bantarmuka\b", r"\bnavigasi\b", r"\bribet\b",
                  r"membingungkan", r"\bbingung\b", r"\bui\b", r"\bux\b"],
    "Performa": [r"\blemot\b", r"\blambat\b", r"\blag\b", r"\bloading\b", r"\bberat\b",
                 r"\bserver\b", r"lama (?:sekali|banget)"],
    "Keamanan/Privasi": [r"\bprivasi\b", r"\bkeamanan\b", r"data pribadi", r"\bbocor\b",
                         r"\bhack", r"\bretas\b", r"\bpenipuan\b", r"\bscam\b"],
    "Dukungan/CS": [r"customer service", r"\bcs\b", r"call center", r"\bhelpdesk\b",
                    r"tidak (?:ada )?(?:respon|direspon|dibalas)", r"\badmin\b", r"hubungi"],
}

# ---------------- Kamus dimensi kualitas informasi (Wang & Strong, 1996) ----------------
DATA_CONTEXT = [r"\bdata\b", r"\binformasi\b", r"\binfo\b", r"\bnik\b", r"\bnama\b", r"\balamat\b",
                r"\bsaldo\b", r"\btagihan\b", r"\bstatus\b", r"\briwayat\b", r"\bjadwal\b",
                r"\bnomor\b", r"\bkartu\b", r"\bdokumen\b", r"\bhistory\b"]

INFO_RULES = {
    "Accuracy": [r"\bakurat\b", r"\bakurasi\b", r"\bvalid\b", r"\bvalidasi\b", r"\bsalah\b",
                 r"\bkeliru\b", r"\bsesuai\b", r"\bbenar\b", r"\bcocok\b", r"\bberbeda\b", r"\bbeda\b"],
    "Relevance": [r"\brelevan\b", r"\bberguna\b", r"\bbermanfaat\b", r"\bmembantu\b", r"\binformatif\b",
                  r"\bjelas\b", r"\bpetunjuk\b", r"\bpanduan\b", r"\bpenjelasan\b", r"\bketerangan\b",
                  r"sesuai kebutuhan", r"mudah dipahami"],
    "Completeness": [r"\blengkap\b", r"\bkosong\b", r"\bmuncul\b", r"\btampil\b", r"\bditemukan\b",
                     r"\bhilang\b", r"\btersedia\b"],
    "Timeliness": [r"\bupdate\b", r"\bdiupdate\b", r"\bterupdate\b", r"\bperbarui\b", r"\bdiperbarui\b",
                   r"\bpembaruan\b", r"\bterbaru\b", r"\bterkini\b", r"real ?time", r"\bsinkron",
                   r"\bterlambat\b", r"\btelat\b", r"\bkadaluarsa\b"],
}

# Pemetaan isu APK -> dimensi kualitas layanan (slide "Kualitas Layanan per Aplikasi dan Isu")
SERVICE_MAP = {
    "Reliability": ["Login", "Kode OTP", "Error", "Menutup/Keluar Sendiri", "Bug"],
    "Performance": ["Performa"],
    "Usability": ["Layout/UI"],
    "Security & Trust": ["Keamanan/Privasi"],
    "Support": ["Dukungan/CS"],
}

ISSUE_PRIORITY = ["Kode OTP", "Login", "Menutup/Keluar Sendiri", "Error", "Bug", "Performa",
                  "Data/Informasi", "Layout/UI", "Keamanan/Privasi", "Dukungan/CS"]


def compile_rules(rules: dict) -> dict:
    return {k: re.compile("|".join(v)) for k, v in rules.items()}


def flag(series: pd.Series, rx) -> pd.Series:
    return series.map(lambda s: 1 if rx.search(s) else 0)


def main():
    df = load_csv(CLEAN_CSV, "python 02_preprocessing.py")
    txt = df["text_clean"].fillna("")

    issue_rx = compile_rules(ISSUE_RULES)
    info_rx = compile_rules(INFO_RULES)
    ctx_rx = re.compile("|".join(DATA_CONTEXT))
    data_word_rx = re.compile(r"\bdata\b|\binformasi\b|\binfo\b")

    # 1) Dimensi kualitas informasi (aspek + konteks data/informasi)
    has_ctx = flag(txt, ctx_rx)
    for dim in INFO_DIMS:
        df[f"dim_{dim}"] = flag(txt, info_rx[dim]) * has_ctx
    df["dim_info_any"] = df[[f"dim_{d}" for d in INFO_DIMS]].max(axis=1)

    # 2) Isu APK (multi-label)
    for label, rx in issue_rx.items():
        df[f"issue_{label}"] = flag(txt, rx)
    df["issue_Data/Informasi"] = ((flag(txt, data_word_rx) == 1) | (df["dim_info_any"] == 1)).astype(int)

    # 3) Dimensi kualitas layanan dari isu APK
    for dim, labels in SERVICE_MAP.items():
        df[f"dim_{dim}"] = df[[f"issue_{l}" for l in labels]].max(axis=1)
    df["dim_any"] = df[[f"dim_{d}" for d in INFO_DIMS + SERVICE_DIMS]].max(axis=1)

    # 4) Isu utama (prioritas) & daftar label
    issue_cols = [c for c in df.columns if c.startswith("issue_")]
    issue_names = [c.replace("issue_", "", 1) for c in issue_cols]

    def primary(row):
        for lab in ISSUE_PRIORITY:
            if row.get(f"issue_{lab}", 0) == 1:
                return lab
        return "Tidak ada isu"

    df["issue_primary"] = df.apply(primary, axis=1)
    df["issue_labels"] = df[issue_cols].apply(
        lambda r: "; ".join(n for n, v in zip(issue_names, r.values) if v == 1), axis=1)

    df.to_csv(ISSUE_CSV, index=False, encoding="utf-8-sig")
    print(f"Disimpan: {ISSUE_CSV}")

    # ---------------- Ringkasan ----------------
    n = len(df)
    share = (df[issue_cols].mean() * 100).rename(lambda c: c.replace("issue_", "", 1)).sort_values()
    print("\n% ulasan yang menyebut tiap isu:")
    print(share.sort_values(ascending=False).round(1).to_string())
    print("\n% ulasan yang menyebut tiap dimensi:")
    dim_cols = [f"dim_{d}" for d in INFO_DIMS + SERVICE_DIMS]
    print((df[dim_cols].mean() * 100).rename(lambda c: c.replace("dim_", "", 1)).round(1).to_string())
    print(f"\nUlasan tanpa dimensi apa pun: {(df['dim_any'] == 0).mean():.1%} (n={n:,})")

    # ---------------- Visualisasi ----------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    share.plot(kind="barh", color="#2F6DB5", ax=ax)
    for i, v in enumerate(share.values):
        ax.text(v, i, f" {v:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("% ulasan")
    ax.set_title("Isu paling sering disebut (multi-label)")
    savefig("04_issue_1_top_isu.png")

    top_apps = df["app_name"].value_counts().head(15).index
    heat = (df[df["app_name"].isin(top_apps)].groupby("app_name")[issue_cols].mean() * 100)
    heat.columns = issue_names
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(heat) + 2))
    sns.heatmap(heat, annot=True, fmt=".0f", cmap="YlOrRd", cbar_kws={"label": "% ulasan"}, ax=ax)
    ax.set_ylabel("")
    ax.set_title("Isu per aplikasi (15 aplikasi dengan ulasan terbanyak)")
    savefig("04_issue_2_heatmap_per_aplikasi.png")

    print("\nCatatan: validasi kamus pada gold sample (cek presisi/recall per isu) "
          "sebelum dipakai sebagai angka final.")


if __name__ == "__main__":
    main()
