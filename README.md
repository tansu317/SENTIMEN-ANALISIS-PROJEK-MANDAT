# Kualitas Informasi Digital Pemerintah: Analisis Sentimen Ulasan

Panduan menjalankan kode ini sesuai presentasi *Kualitas Layanan Digital Pemerintah - Analisis Sentimen (New Revision)*.

Tugas paper yang dijawab kode ini:

> Bagaimana analisis sentimen ulasan pengguna dapat digunakan untuk mengukur persepsi kualitas informasi pada aplikasi mobile pemerintah?

Tiga sub-pertanyaan:

| Kode | Pertanyaan | Dijawab di langkah |
|---|---|---|
| RQ1 | Dimensi kualitas informasi apa yang muncul di ulasan? | 03b (topik LDA) dan 04 (isu serta dimensi) |
| RQ2 | Bagaimana hasil Machine Learning dan LLM berbeda? | 03a, 03b, 03c, lalu dibandingkan di 05 |
| RQ3 | Bagaimana sentimen tiap dimensi menjadi indikator perceived quality? | 05 |

Pendekatan di slide: kuantitatif deskriptif. Sentimen adalah bukti persepsi pengguna, bukan angka kualitas data internal aplikasi.

## Yang benar-benar dijalankan kode ini

Slide menyebut banyak model. Kode ini hanya menjalankan yang berikut.

| Skenario di slide | Yang dijalankan | Yang tidak dijalankan |
|---|---|---|
| Machine Learning supervised | IndoBERT (`mdhugol/indonesia-bert-sentiment-classification`), inferensi tanpa training ulang | Naive Bayes, SVM, Random Forest |
| Machine Learning unsupervised | K-Means (3 klaster) dan LDA | — |
| AI Classification (LLM) | IBM Granite 3.3 8B Instruct lewat Replicate | GPT-4o, Claude, Gemini |
| Sumber data | Google Play Store, bahasa Indonesia | App Store |

Empat dimensi informasi mengikuti Wang & Strong (1996): Accuracy, Relevance, Completeness, Timeliness. Lima dimensi layanan mengikuti DeLone & McLean serta Pham dkk.: Reliability, Performance, Usability, Security & Trust, Support.

## Urutan kerja

```text
01 kumpulkan ulasan
        |
02 bersihkan teks
        |
        +-- 03a IndoBERT --------+
        +-- 03b K-Means + LDA ---+--> 05 skor kualitas dan perbandingan metode
        +-- 03c Granite (LLM) ---+
        |
04 tandai isu dan dimensi (boleh setelah 02, tidak menunggu 03)
```

03a, 03b, dan 03c saling independen. Langkah 05 memakai metode yang file hasilnya sudah ada. Langkah 04 wajib selesai sebelum 05.

Jalankan dari folder proyek dengan Python yang sama. Di laptop ini:

```powershell
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" -m pip install -r requirements.txt
```

Jangan memakai `npm install`. Proyek ini Python. Paket harus terpasang di interpreter yang dipakai tombol Run, bukan di environment lain.

## 01 — Data collection

**Menjawab bagian paper:** objek dan sumber data. Ulasan menjadi bukti persepsi, sesuai DeLone & McLean: kepuasan pengguna boleh dibaca dari umpan balik pengguna.

**Yang dilakukan:** mengambil teks, rating, dan tanggal ulasan terbaru dari Google Play Store untuk setiap aplikasi di daftar `APPS` (`01_data_collection.py`). Bahasa dan negara: Indonesia. Rating disimpan, tetapi tidak dipakai sebagai label sentimen.

```powershell
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 01_data_collection.py --count 500
```

`--count 500` berarti paling banyak 500 ulasan per aplikasi. `--apps 1 4 9` mengambil hanya nomor aplikasi tersebut (nomor mulai dari 1). `--append` menggabungkan dengan file yang sudah ada.

**Luaran:** `data/01_raw_reviews.csv`

**Untuk paper:** tulis jumlah aplikasi, jumlah ulasan, periode tanggal (`at`), dan bahwa unit analisis adalah satu ulasan berbahasa Indonesia. Daftar aplikasi adalah kerangka pemilihan layanan pemerintah yang tersedia di Play Store dan punya ulasan, bukan daftar resmi sembilan aplikasi prioritas SPBE.

## 02 — Preprocessing

**Menjawab bagian paper:** menyiapkan korpus sebelum klasifikasi. Slide meminta hapus duplikat, buang karakter tidak valid, dan normalisasi teks.

**Yang dilakukan:**

1. Buang ulasan tanpa teks dan duplikat `reviewId`.
2. Buang ulasan yang terlalu pendek.
3. Buat dua versi teks:
   - `text_light`: URL, emoji, dan karakter aneh dibuang; huruf besar-kecil dipertahankan. Dipakai LLM agar nuansa kalimat tetap ada.
   - `text_clean`: huruf kecil, slang diringkas (`gak` menjadi `tidak`), huruf berulang diringkas. Dipakai IndoBERT, K-Means, LDA, dan ekstraksi isu.
4. Ambil sampel acak sampai 300 ulasan menjadi template label manual.

```powershell
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 02_preprocessing.py
```

**Luaran:**

- `data/02_clean_reviews.csv` — korpus yang dipakai semua langkah berikutnya
- `data/02_gold_template.csv` — lembar label manual, masih kosong

**Untuk paper:** laporkan jumlah ulasan sebelum dan sesudah pembersihan (tercetak di terminal) serta bahwa normalisasi slang dilakukan karena ulasan Play Store informal.

## Label manual (`gold_sample`) — isi sebelum mengklaim akurasi

File ini **tidak** diperlukan agar 03 dan 05 selesai. File ini diperlukan jika paper melaporkan akurasi atau macro F1.

1. Buka `data/02_gold_template.csv`.
2. Isi kolom `gold_sentiment` dengan persis salah satu: `Positive`, `Neutral`, atau `Negative`. Jangan menyalin rating bintang.
3. Simpan salinannya sebagai `data/gold_sample.csv`.

Saat 03a, 03b, 03c, atau 05 dijalankan ulang, skrip membandingkan prediksi dengan label ini dan menulis confusion matrix. Kesepakatan Cohen's kappa di langkah 05 adalah kesepakatan **antar-metode**, bukan kesepakatan dua orang anotator. Kolom label manusia di file ini hanya satu.

## 03 — Klasifikasi sentimen (RQ2)

Tiga metode memberi label `Positive`, `Neutral`, atau `Negative` pada ulasan yang sama. Perbedaan label inilah bahan RQ2.

### 03a — IndoBERT (supervised)

Model bahasa Indonesia yang sudah dilatih untuk sentimen. Kode ini tidak melatih ulang model; ia hanya memprediksi.

```powershell
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 03a_sentiment_indobert.py --batch-size 32
```

Di komputer tanpa GPU, kecilkan `--batch-size` (16 atau 8) jika memori habis. Unduhan model pertama kali butuh internet.

**Luaran:** `data/03a_sentiment_indobert.csv` (kolom `sentiment_indobert`) dan `figures/03a_indobert_*.png`

**Untuk paper:** sebut sebagai skenario Machine Learning supervised yang dipakai. Jangan menulis bahwa Naive Bayes atau SVM dijalankan. Grafik distribusi, komposisi per aplikasi, tren bulanan, dan kata teratas bisa masuk hasil deskriptif. Grafik "vs rating" hanya sanity check: rating bukan label kebenaran.

### 03b — K-Means dan LDA (unsupervised)

Dua analisis tanpa label awal:

- **K-Means (k = 3)** mengelompokkan ulasan yang mirip secara TF-IDF. Klaster lalu diberi nama sentimen dengan leksikon kata positif/negatif: rata-rata terendah = Negative, tertinggi = Positive, tengah = Neutral. Rating tidak dipakai untuk menamai klaster.
- **LDA** mencari topik tersembunyi (login, OTP, server, data, dan sebagainya). Ini bahan RQ1: isu apa yang mengelompok di ulasan.

```powershell
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 03b_sentiment_unsup.py --topics 8
```

**Luaran:** `data/03b_sentiment_unsup.csv` (kolom `sentiment_unsup`, klaster, topik) dan `figures/03b_unsup_*.png`

**Untuk paper:** baca kata kunci tiap topik LDA, lalu beri nama topik dengan bahasa sendiri (misalnya "kegagalan login"). Tulis bahwa penamaan sentimen klaster bergantung pada leksikon, sehingga hasil unsupervised perlu dicek ke `gold_sample` bila akurasi dilaporkan. Silhouette score yang tercetak menggambarkan kerapian klaster, bukan akurasi sentimen.

### 03c — IBM Granite lewat Replicate (LLM)

Model membaca `text_light` dalam batch (default 20 ulasan) lewat prompt. Keluaran yang diminta: sentimen dan satu label isu (`Bug`, `Error`, `Login`, `Layout`, `Kode OTP`, `Menutup/Keluar Sendiri`, `Data/Informasi`, `Tidak Ada`).

Replicate adalah layanan yang menjalankan Granite di server mereka. Token adalah kunci akun, sekaligus penanda bahwa pemanggilan ini berbayar. Tanpa token, skrip berhenti sebelum klasifikasi. Token dibuat di [replicate.com/account/api-tokens](https://replicate.com/account/api-tokens).

Di PowerShell, pada jendela yang sama dengan perintah run:

```powershell
$env:REPLICATE_API_TOKEN="r8_token_anda"
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 03c_sentiment_llm.py --limit 200
```

`--limit 200` untuk uji coba. Hapus `--limit` bila seluruh korpus akan dikirim ke API. Cache ada di `data/03c_llm_cache.jsonl`: ulasan yang sudah berhasil tidak dipanggil ulang. Jangan menempel token ke chat, README, atau file yang di-commit.

Pesan `No module named 'google.colab'` di laptop normal. Itu hanya jalur cadangan untuk secret Colab. Yang menentukan adalah `REPLICATE_API_TOKEN`.

**Luaran:** `data/03c_sentiment_llm.csv` (kolom `sentiment_llm` dan `apk_label_llm`) dan `figures/03c_llm_*.png`

**Untuk paper:** sebut sebagai skenario AI Classification zero-shot. Model yang dijalankan hanya Granite 3.3 8B, bukan GPT-4o, Claude, atau Gemini. Jika `--limit` dipakai, tulis jumlah ulasan yang benar-benar diklasifikasi. Jangan membandingkan 176 ulasan LLM dengan 14 ribu ulasan IndoBERT seolah keduanya mencakup korpus yang sama.

## 04 — Ekstraksi isu dan dimensi (RQ1)

**Menjawab bagian paper:** menurunkan konstruk kualitas menjadi sinyal yang bisa dihitung di teks ulasan (slide "Dari Teori ke Data").

**Yang dilakukan:** kamus regex pada `text_clean`, multi-label.

- Isu aplikasi: Login, Kode OTP, Bug, Error, Menutup/Keluar Sendiri, Layout/UI, Performa, Keamanan/Privasi, Dukungan/CS, Data/Informasi.
- Dimensi informasi hanya ditandai jika ulasan menyebut aspek itu **dan** konteks data/informasi (kata seperti data, informasi, NIK, status). Tujuannya: "aplikasinya sudah update" tidak dihitung sebagai ketepatan waktu informasi.
- Dimensi layanan diturunkan dari isu: misalnya Login, OTP, Error, Bug, dan crash masuk Reliability; lag masuk Performance.

Polaritas tidak ada di kamus. Kata "akurat" atau "salah" hanya menandai bahwa dimensi Accuracy disebut. Positif atau negatifnya datang dari label sentimen langkah 03. Ini mencegah skor dimensi otomatis jelek hanya karena kamusnya berisi keluhan.

```powershell
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 04_issue_extraction.py
```

**Luaran:** `data/04_issues.csv` serta `figures/04_issue_1_top_isu.png` dan `figures/04_issue_2_heatmap_per_aplikasi.png`

**Untuk paper (RQ1):** urutkan isu dari persentase yang tercetak di terminal. Itu jawaban "isu apa yang muncul". Lalu petakan isu dominan ke dimensi pada slide kualitas layanan. Contoh bacaan: Login tinggi berarti sinyal Reliability, bukan bukti bahwa server benar-benar down. Kamus belum divalidasi presisi/recall; tulis itu sebagai keterbatasan.

## 05 — Quality mapping (RQ2 dan RQ3)

**Menjawab bagian paper:** mengubah sentimen pada ulasan yang menyebut suatu dimensi menjadi skor persepsi.

Skor pada ulasan yang menyebut dimensi itu:

```text
PQI  = (jumlah Positive - jumlah Negative) / n
Skor = (PQI + 1) x 50
```

Skor 50 netral, di bawah 50 persepsi cenderung negatif, di atas 50 cenderung positif. Rentang 0–100.

```powershell
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe" 05_quality_mapping.py --primary IndoBERT
```

`--primary` memilih metode untuk heatmap dan peringkat aplikasi: `IndoBERT`, `Unsupervised`, atau `LLM (Granite)`. Jika file metode itu belum ada, skrip memakai metode yang tersedia. `--min-n 30` menyembunyikan sel yang ulasannya terlalu sedikit untuk ditampilkan di grafik. Angka tetap ada di CSV, dengan catatan `n<30 (tidak andal)`.

**Luaran:**

| File | Isi | Dipakai untuk |
|---|---|---|
| `data/05_method_agreement.csv` | persen setuju dan Cohen's kappa antar-metode | RQ2 |
| `data/05_method_vs_gold.csv` | akurasi dan macro F1 terhadap label manual, hanya jika `gold_sample.csv` ada | evaluasi model |
| `data/05_quality_by_dimension.csv` | skor tiap dimensi per metode | RQ3 |
| `data/05_quality_by_app_dimension.csv` | skor tiap aplikasi x dimensi | prioritas perbaikan per aplikasi |
| `figures/05_*.png` | kappa, batang skor, heatmap, peringkat aplikasi | lampiran hasil |

**Cara menulis RQ2:** bandingkan distribusi Positive/Neutral/Negative ketiga metode pada irisan ulasan yang sama. Kappa mendekati 1 berarti metode sepakat; mendekati 0 berarti labelnya berbeda. Jelaskan perbedaan itu dari sifat metode: IndoBERT memakai pola model bahasa, K-Means memakai kemiripan kata lalu leksikon, Granite memakai instruksi prompt.

**Cara menulis RQ3:** ambil skor dimensi informasi (Accuracy, Relevance, Completeness, Timeliness) sebagai indikator perceived information quality. Skor Reliability, Performance, Usability, Security & Trust, dan Support adalah perceived service quality, bukan kualitas informasi. Sel dengan n kecil jangan dijadikan temuan utama. Satu ulasan yang menyebut dua dimensi menerima polaritas yang sama untuk keduanya, karena sentimen dihitung per ulasan, bukan per aspek. Tulis keterbatasan ini.

Jika langkah 05 berhenti dengan `04_issues.csv tidak ditemukan`, jalankan langkah 04 dulu. Jika berhenti dengan `Belum ada hasil sentimen`, jalankan minimal satu dari 03a, 03b, atau 03c.

## Checklist jawaban paper

1. **Metode.** Lima tahap di atas, sumber Play Store, tiga metode yang benar-benar dijalankan.
2. **RQ1.** Persentase isu dari terminal langkah 04, nama topik LDA dari langkah 03b, lalu hubungkan ke dimensi Wang & Strong dan dimensi layanan.
3. **RQ2.** Distribusi sentimen 03a/03b/03c dan tabel `05_method_agreement.csv`. Tambahkan macro F1 hanya setelah `gold_sample.csv` diisi dan skrip 03 serta 05 dijalankan ulang.
4. **RQ3.** Skor di `05_quality_by_dimension.csv` dan peringkat aplikasi di `05_4_peringkat_aplikasi.png`. Pisahkan dimensi informasi dari dimensi layanan. Laporkan n tiap sel.
5. **Keterbatasan.** Bukan App Store; bukan Naive Bayes/SVM/GPT-4o; kamus isu belum diuji presisi/recall; sentimen per ulasan, bukan per aspek; LLM berbayar dan bisa mencakup subset jika `--limit` dipakai.

## Google Colab

Environment laptop tidak bisa disalin. Unggah semua file `.py` ke satu folder Colab, lalu:

```python
!pip install -r requirements.txt
%run 01_data_collection.py --count 500
%run 02_preprocessing.py
%run 03a_sentiment_indobert.py --batch-size 64
%run 03b_sentiment_unsup.py --topics 8
%run 04_issue_extraction.py
%run 05_quality_mapping.py --primary IndoBERT
```

Untuk 03c, simpan token Replicate sebagai secret Colab bernama `api_token`, lalu `%run 03c_sentiment_llm.py --limit 200`. Runtime GPU membantu 03a. File `data/` dan `figures/` hilang jika runtime direset; salin ke Drive sebelum sesi ditutup.
