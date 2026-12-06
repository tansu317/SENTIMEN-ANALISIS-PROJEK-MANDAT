# Kualitas Informasi Digital Pemerintah: Analisis Sentimen Ulasan

Kode pendukung paper:

> *Kualitas Informasi Digital Pemerintah: Analisis Sentimen Ulasan Pengguna sebagai Instrumen Pengukuran Persepsi Kualitas Informasi Aplikasi Mobile Pemerintah pada Google Play Store*  
> Kelas A — Kelompok 4 (Fasilkom UI)

Naskah final: [`paper/Kelas_A-Kelompok_4_Paper.pdf`](paper/Kelas_A-Kelompok_4_Paper.pdf)

## Pertanyaan penelitian (sesuai paper final)

Pertanyaan utama: bagaimana analisis sentimen ulasan pengguna dapat digunakan untuk mengukur persepsi kualitas informasi pada aplikasi mobile pemerintah?

| Kode | Pertanyaan | Dijawab di langkah |
|---|---|---|
| **RQ1** | Dimensi kualitas informasi apa saja yang dapat diidentifikasi dan dikelompokkan dari ulasan pengguna? | `03b` (LDA) + `04` (isu & dimensi) |
| **RQ2** | Bagaimana hasil klasifikasi sentimen berbasis ML supervised (**IndoBERT**) dan unsupervised (**K-Means**) berbeda dalam mengidentifikasi sentimen pengguna? | `03a`, `03b`, evaluasi vs gold di `05` |
| **RQ3** | Bagaimana perbandingan persepsi kualitas informasi antaraplikasi (terbaik vs terburuk), dan keluhan negatif apa yang dapat dijadikan bahan evaluasi? | `05` (skor IQ per aplikasi) + baca ulang ulasan negatif |

Pendekatan: kuantitatif deskriptif. Sentimen adalah bukti **persepsi** pengguna (PIQ), bukan ukuran kualitas data internal aplikasi.

## Temuan ringkas paper (korpus final)

| Item | Angka |
|---|---|
| Aplikasi | 33 |
| Ulasan mentah / bersih | 28.123 / **27.774** |
| Maks. ulasan per app | 1.000 (terbaru, `lang=id`, `country=id`) |
| Gold standard | 300 dilabeli 3 anotator → **221** masih di korpus final; Fleiss’ κ = **0,82** |
| Sinyal 4 dimensi informasi | **3,9%** ulasan (`dim_info_any`) |
| IndoBERT vs gold | akurasi **85,1%**, macro-F1 **0,724** |
| K-Means vs gold | akurasi **37,1%**, macro-F1 **0,325** |
| Kesepakatan IndoBERT–K-Means | agreement 29,8%; Cohen’s κ ≈ **0,10** |
| Skor IQ (n≥30, 18 app) | SIMPKB **76,3** … OSS **3,8**, M-Pajak **4,1**, Mobile JKN Faskes **4,2** |

Empat dimensi informasi: Wang & Strong (1996) — Accuracy, Relevance, Completeness, Timeliness.  
Lima dimensi layanan pendukung: Reliability, Performance, Usability, Security & Trust, Support.

## Yang dijalankan vs yang tidak

| Skenario | Di paper / kode utama | Catatan |
|---|---|---|
| ML supervised | IndoBERT (`mdhugol/indonesia-bert-sentiment-classification`), inferensi | Tanpa training ulang |
| ML unsupervised | K-Means (k=3) + LDA (8 topik) | Label sentimen klaster via leksikon, bukan rating |
| Sumber data | Google Play Store, bahasa Indonesia | Bukan App Store |
| LLM (Granite) | **Tidak** dipakai untuk jawaban RQ2/RQ3 di paper final | Skrip `03c_sentiment_llm.py` tetap ada untuk eksperimen opsional |
| Naive Bayes / SVM / GPT-4o / Claude / Gemini | Tidak dijalankan | — |

## Struktur repositori

```text
01_data_collection.py      # scrape Play Store
02_preprocessing.py        # text_clean + template gold
03a_sentiment_indobert.py   # RQ2 supervised
03b_sentiment_unsup.py      # RQ2 unsupervised + LDA (RQ1)
03c_sentiment_llm.py        # opsional (bukan temuan paper final)
04_issue_extraction.py      # RQ1 kamus isu/dimensi
05_quality_mapping.py       # RQ2 kappa/F1 + RQ3 skor
common.py                   # path, konstanta, plot bantu
colab_pipeline.ipynb        # notebook Google Colab
requirements.txt
paper/                      # naskah PDF final
data_2/                     # luaran korpus final (~28k) — selaras paper
figures_2/                  # grafik korpus final
data/ , figures/            # putaran awal (~14k); boleh diabaikan untuk replikasi paper
```

Folder luaran dipilih lewat env (lihat `common.py`):

| Mode | Env | Perintah tipikal |
|---|---|---|
| Putaran paper (disarankan) | `PIPELINE_DATA_DIR=data_2`, `PIPELINE_FIG_DIR=figures_2` | `--count 1000` |
| Putaran awal | default `data/`, `figures/` | `--count 500` |

## Urutan kerja

```text
01 kumpulkan ulasan
        |
02 bersihkan teks (+ template gold)
        |
        +-- 03a IndoBERT --------+
        +-- 03b K-Means + LDA ---+--> 05 skor kualitas & evaluasi
        |
04 tandai isu dan dimensi (boleh setelah 02)
```

`03a` dan `03b` harus dijalankan pada **korpus bersih yang sama** (satu daftar `reviewId`) agar RQ2 adil.

## Instalasi

```powershell
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" -m pip install -r requirements.txt
```

Proyek ini Python (bukan `npm`). Paket harus terpasang di interpreter yang sama dengan yang menjalankan skrip.

## Replikasi hasil paper (putaran 2)

Di PowerShell, dari folder proyek:

```powershell
$env:PIPELINE_DATA_DIR="data_2"
$env:PIPELINE_FIG_DIR="figures_2"

& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 01_data_collection.py --count 1000
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 02_preprocessing.py
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 03a_sentiment_indobert.py --batch-size 32
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 03b_sentiment_unsup.py --topics 8
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 04_issue_extraction.py
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 05_quality_mapping.py --primary IndoBERT
```

Tanpa GPU, kecilkan `--batch-size` IndoBERT (16 atau 8). Enam aplikasi mungkin tidak mencapai 1.000 ulasan karena stok Play Store terbatas.

### 01 — Data collection

Mengambil teks, rating, dan tanggal ulasan terbaru per aplikasi di daftar `APPS` (`01_data_collection.py`). Rating disimpan tetapi **tidak** dipakai sebagai label sentimen.

**Luaran:** `data_2/01_raw_reviews.csv`

### 02 — Preprocessing

1. Buang ulasan tanpa teks dan duplikat.
2. Buat `text_clean` (huruf kecil, slang dinormalisasi, huruf berulang diringkas) untuk IndoBERT, K-Means, LDA, dan ekstraksi isu.
3. Buat `text_light` (nuansa lebih utuh) untuk eksperimen LLM opsional.
4. Ambil 300 ulasan acak → `02_gold_template.csv`.

**Luaran:** `data_2/02_clean_reviews.csv`, `data_2/02_gold_template.csv`

### Gold standard (`gold_sample.csv`) — wajib untuk angka akurasi/F1 di paper

Paper: tiga penilai, label mayoritas, Fleiss’ κ = 0,82; **221** ulasan yang masih ada di korpus final dipakai evaluasi.

1. Isi `gold_sentiment` dengan tepat: `Positive`, `Neutral`, atau `Negative`.
2. Simpan sebagai `data_2/gold_sample.csv` (atau salin dari `data/gold_sample.csv` jika sudah ada).
3. Jalankan ulang `03a` / `03b` / `05` agar confusion matrix dan macro-F1 tercetak.

Cohen’s κ di langkah `05` antar IndoBERT dan K-Means adalah kesepakatan **antar-metode**, bukan antar-anotator.

### 03a — IndoBERT (RQ2 supervised)

**Luaran:** `data_2/03a_sentiment_indobert.csv`, `figures_2/03a_indobert_*.png`

### 03b — K-Means + LDA (RQ2 unsupervised + bahan RQ1)

- K-Means (k=3) pada TF-IDF + SVD; nama sentimen dari skor leksikon.
- LDA 8 topik untuk tema laten (bahan RQ1).

**Luaran:** `data_2/03b_sentiment_unsup.csv`, `figures_2/03b_unsup_*.png`

### 03c — LLM Granite (opsional, di luar jawaban paper final)

```powershell
$env:REPLICATE_API_TOKEN="r8_token_anda"
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 03c_sentiment_llm.py --limit 200
```

Hapus `--limit` hanya jika seluruh korpus akan dikirim ke API (berbayar). Cache: `03c_llm_cache.jsonl`. Jangan commit token.

### 04 — Ekstraksi isu dan dimensi (RQ1)

Kamus regex multi-label pada `text_clean`. Dimensi informasi hanya ditandai jika ada kata aspek **dan** konteks data/informasi. Polaritas datang dari label sentimen langkah 03, bukan dari kamus.

**Luaran:** `data_2/04_issues.csv`, `figures_2/04_issue_*.png`

### 05 — Quality mapping (RQ2 & RQ3)

```text
PQI  = (jumlah Positive − jumlah Negative) / n
Skor = (PQI + 1) × 50     # 50 = netral; rentang 0–100
```

`--primary IndoBERT` untuk heatmap dan peringkat (klasifikator yang dipakai paper setelah RQ2). `--min-n 30` mengosongkan sel heatmap yang ulasannya terlalu sedikit.

**Luaran utama:**

| File | Dipakai untuk |
|---|---|
| `05_method_agreement.csv` | kappa / agreement antar-metode (RQ2) |
| `05_method_vs_gold.csv` | akurasi & macro-F1 vs gold (RQ2) |
| `05_quality_by_dimension.csv` | skor per dimensi (RQ1/RQ3) |
| `05_quality_by_app_dimension.csv` | skor aplikasi × dimensi; filter Info Quality untuk RQ3 |
| `figures_2/05_*.png` | kappa, batang skor, heatmap, peringkat |

**RQ3 di paper:** bandingkan aplikasi dengan Skor IQ (Info Quality gabungan, n≥30) tertinggi dan terendah, lalu baca keluhan negatif terkait data (identitas tidak cocok, data hilang setelah update, status tidak diperbarui).

## Google Colab

Pakai notebook [`colab_pipeline.ipynb`](colab_pipeline.ipynb):

1. Runtime → GPU (T4) untuk IndoBERT.
2. Mount Drive / unggah file `.py` + `requirements.txt`.
3. Set `MODE = "putaran2"` di sel mode data.
4. Jalankan `01` → `05` berurutan.
5. Salin `data_2/` dan `figures_2/` ke Drive sebelum runtime reset.

## Checklist selaras paper

1. **Metode.** Play Store, 33 app, IndoBERT + K-Means/LDA, kamus dimensi, skor PQI.
2. **RQ1.** % isu dari `04`, topik LDA dari `03b`, % dan skor Accuracy / Relevance / Completeness / Timeliness; pisahkan dari Reliability layanan.
3. **RQ2.** Distribusi label + evaluasi vs gold (221); laporkan bahwa K-Means tidak layak sebagai klasifikator sentimen utama.
4. **RQ3.** Peringkat Skor IQ (n≥30) + substansi keluhan pada app terburuk; implikasi tata kelola data (steward, Satu Data, indikator pelengkap SPBE).
5. **Keterbatasan.** Hanya Play Store; jendela waktu antar-app tidak setara; gold netral kecil (n=21); kamus belum diuji presisi/recall; sentimen per ulasan bukan per aspek; LLM bukan bagian temuan final.

## Sitasi singkat model & teori (seperti di paper)

- Wang & Strong (1996) — dimensi kualitas data / informasi  
- DeLone & McLean — kualitas informasi & kepuasan  
- IndoBERT / IndoLEM, IndoNLU — model bahasa Indonesia  
- Model inferensi: `mdhugol/indonesia-bert-sentiment-classification`
