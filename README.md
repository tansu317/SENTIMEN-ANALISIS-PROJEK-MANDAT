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
data_3/ , figures_3/        # korpus sama dengan data_2, gold 1.000 (221 manusia + 779 AI)
data/ , figures/            # putaran awal (~14k); boleh diabaikan untuk replikasi paper
```

Folder luaran dipilih lewat env (lihat `common.py`):

| Mode | Env | Perintah tipikal |
|---|---|---|
| Putaran paper (disarankan) | `PIPELINE_DATA_DIR=data_2`, `PIPELINE_FIG_DIR=figures_2` | `--count 1000` |
| Putaran awal | default `data/`, `figures/` | `--count 500` |
| Putaran 3 (gold 1.000) | `PIPELINE_DATA_DIR=data_3`, `PIPELINE_FIG_DIR=figures_3` | salin raw dari `data_2`, lewati 01 |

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
4. Buat / perluas gold sample (`--gold-n`, opsional `--keep-gold`).

**Luaran:** `data_2/02_clean_reviews.csv`, `data_2/02_gold_template.csv`, `data_2/gold_sample.csv`

### Gold standard (`gold_sample.csv`) — wajib untuk angka akurasi/F1

**Di paper final:** 300 ulasan dilabeli 3 anotator (Fleiss’ κ = 0,82); **221** di antaranya ada di korpus 27.774 dan dipakai Tabel II.

**Perluasan ke 1.000 (siap anotasi lanjutan):** 300 label lama dipertahankan; 700 ulasan baru ditambah secara terstratifikasi menurut rating (mid-rating 2–4 diprioritaskan agar peluang netral lebih besar). Backup 300 lama: `data_2/gold_sample_backup_300.csv`.

```powershell
$env:PIPELINE_DATA_DIR="data_2"
$env:PIPELINE_FIG_DIR="figures_2"
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 02_preprocessing.py --expand-gold-only --gold-n 1000 --keep-gold
```

1. Buka `data_2/gold_sample.csv` (atau `02_gold_template.csv`).
2. Isi `gold_sentiment` kosong dengan tepat: `Positive`, `Neutral`, atau `Negative`.
3. Idealnya 2–3 anotator + mayoritas (seperti paper); jangan menyalin rating bintang.
4. Setelah label baru terisi, evaluasi ulang (prediksi IndoBERT/K-Means sudah ada di CSV, tidak perlu inferensi ulang):

```powershell
$env:PIPELINE_DATA_DIR="data_2"; $env:PIPELINE_FIG_DIR="figures_2"
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 05_quality_mapping.py --primary IndoBERT
```

Cohen’s κ di langkah `05` antar IndoBERT dan K-Means adalah kesepakatan **antar-metode**, bukan antar-anotator. Angka F1/akurasi baru (N>221) baru berubah setelah 700 baris kosong dilabeli.

### Putaran 3 (`data_3/`, `figures_3/`) — gold 1.000 ulasan

Korpus sama persis dengan `data_2` (`01_raw_reviews.csv` disalin, bukan scrape ulang, agar `reviewId` gold tidak hilang). Gold sample berisi 1.000 ulasan yang **semuanya ada di korpus** 27.774. Kolom `sumber_label` menunjukkan asal setiap label:

| `sumber_label` | n | Negative | Neutral | Positive |
|---|---|---|---|---|
| `manusia: 3 penilai (paper)` | 221 | 121 | 21 | 79 |
| `AI: Cursor agent (belum divalidasi manusia)` | 779 | 385 | 78 | 316 |
| **Total** | **1.000** | **506** | **99** | **395** |

779 label AI terdiri atas 700 baris yang sebelumnya kosong ditambah 79 sampel pengganti untuk label manusia yang `reviewId`-nya tidak ada di korpus. Label AI diberikan hanya dari teks ulasan (tanpa rating bintang dan tanpa prediksi model), dalam urutan acak.

> **Penting untuk paper:** label AI **bukan** anotasi manusia. Jangan menyebutnya gold standard manusia dan jangan memasukkannya ke Fleiss’ κ. Laporkan metrik terpisah (manusia n=221, AI n=779, gabungan n=1.000), atau validasi label AI dengan anotator manusia terlebih dahulu.

LLM (03c) tidak dijalankan di putaran ini.

Hasil evaluasi (`data_3`):

| Subset gold | n | Metode | Akurasi | Macro-F1 | F1 Pos / Net / Neg |
|---|---|---|---|---|---|
| Manusia (paper) | 221 | IndoBERT | 0,851 | 0,724 | 0,95 / 0,33 / 0,89 |
| Manusia (paper) | 221 | K-Means | 0,371 | 0,325 | 0,14 / 0,20 / 0,63 |
| Label AI | 779 | IndoBERT | 0,832 | 0,726 | 0,94 / 0,38 / 0,86 |
| Label AI | 779 | K-Means | 0,356 | 0,329 | 0,17 / 0,18 / 0,63 |
| Gabungan | 1.000 | IndoBERT | 0,836 | 0,726 | 0,94 / 0,37 / 0,87 |
| Gabungan | 1.000 | K-Means | 0,359 | 0,328 | 0,17 / 0,18 / 0,63 |

Kappa IndoBERT–K-Means tetap 0,10 (n=27.774). Subset manusia identik dengan Tabel II paper, sehingga korpus `data_3` terbukti sama dengan `data_2`.

```powershell
$env:PIPELINE_DATA_DIR="data_3"; $env:PIPELINE_FIG_DIR="figures_3"
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 02_preprocessing.py
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 03a_sentiment_indobert.py --batch-size 32
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 03b_sentiment_unsup.py --topics 8
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 04_issue_extraction.py
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 05_quality_mapping.py --primary IndoBERT
```

`02_preprocessing.py` tanpa `--keep-gold` hanya menulis template dan tidak menimpa `gold_sample.csv` yang sudah berlabel.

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
5. **Keterbatasan.** Hanya Play Store; jendela waktu antar-app tidak setara; gold netral kecil (n=21; di `data_3` menjadi 99 tetapi 78 di antaranya label AI); kamus belum diuji presisi/recall; sentimen per ulasan bukan per aspek; LLM bukan bagian temuan final.

## Sitasi singkat model & teori (seperti di paper)

- Wang & Strong (1996) — dimensi kualitas data / informasi  
- DeLone & McLean — kualitas informasi & kepuasan  
- IndoBERT / IndoLEM, IndoNLU — model bahasa Indonesia  
- Model inferensi: `mdhugol/indonesia-bert-sentiment-classification`
