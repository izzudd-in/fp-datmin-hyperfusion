# Rancangan Final Project Data Mining — Kelompok 2

**Prediksi popularitas postingan media sosial multimodal (gambar + teks + metadata)**
Acuan: HyperFusion (Ye dkk., ACM MM '25) — https://arxiv.org/abs/2507.00926

> Status dokumen: **draf untuk dicek tim**. Bagian bertanda **[U]** adalah usulan yang belum disetujui:
> beri tanda setuju atau ubah. Bagian bertanda **[S]** sudah disepakati. Daftar semua keputusan yang perlu dikonfirmasi
> ada di [§11](#11-keputusan-yang-perlu-dikonfirmasi).

---

## 1. Tujuan & definisi masalah

- **Tugas:** regresi. Input: satu postingan Flickr (foto, judul, tag, kategori, waktu, lokasi, info user).
  Output: skor popularitas `label = log2(views/hari + 1)`.
- **Metrik utama** (sama dengan SMP Challenge dan paper):
  - **SRC** (Spearman rank correlation, ↑): apakah urutan prediksi sama dengan urutan aslinya.
  - **MAE** (mean absolute error, ↓): rata-rata selisih absolut skor.
- **Metrik tambahan** (semua skenario):
  - MAE pada **10% label terendah** dan **10% label tertinggi**, karena paper menyebut prediksi cenderung konservatif
    di skor ekstrem.
  - **Interval kepercayaan 95% (bootstrap 1.000×)** untuk SRC dan MAE di data test, supaya bisa dibilang
    "model A lebih baik dari B" hanya kalau selisihnya lebih besar dari noise. **[U]**

## 2. Dataset

| Item | Nilai |
|---|---|
| Sumber | `smpchallenge/SMP-Image` (HuggingFace, gated), split **train** (305.613 postingan berlabel) |
| Periode | 28 Feb 2015 – 29 Feb 2016 |
| Modalitas | citra (foto ≤500 px) + teks (judul, tag, deskripsi user) + tabular (waktu, lokasi, kategori, user) |
| Dipakai | **50.000 postingan** (memenuhi syarat minimal 1.000 citra) **[S: sebagian data] [U: 50 ribu]** |
| Tidak dipakai | split test HF (180.581 baris, label disembunyikan = −1) **[S]** |

**Keterbatasan data (masuk laporan):**
- Tidak ada follower, following, maupun total views user, padahal fitur ini masuk top-5 feature importance di paper.
  Penggantinya: **riwayat popularitas user** (rata-rata label postingan lain milik user, dihitung fold-safe) dan
  jumlah postingan user. **[S]**
- Lokasi sangat jarang terisi (±12% postingan punya koordinat).
- Karakter non-ASCII pada judul sudah hilang dari sumbernya (mis. "Bayern Mnchen").
- Karena data lebih sedikit dan fiturnya tidak lengkap, hasil kita kemungkinan **di bawah** angka paper (SRC 0,7324).
  Itu wajar dan akan dijelaskan.

## 3. Sampling & pembagian data (notebook 00, sudah dibuat)

1. Urutkan 305.613 postingan berdasarkan `Postdate`.
2. Ambil 50.000 baris berjarak sama di urutan waktu (≈ setiap baris ke-6) → sampel menyebar rata sepanjang tahun.
3. **40.000 terlama = train**, **10.000 terbaru = test** (holdout temporal). **[U]**

| Split | n | Periode | Mean label | Std |
|---|---|---|---|---|
| train | 40.000 | 28 Feb 2015 – 17 Jan 2016 | 6,404 | 2,471 |
| test | 10.000 | 17 Jan 2016 – 29 Feb 2016 | 6,427 | 2,478 |

Kenapa dibagi berdasarkan waktu: di dunia nyata model dilatih dengan data lama lalu memprediksi postingan baru.
Split acak membuat skor terlihat lebih bagus dari kenyataan, dan hal ini diuji di Skenario Anggota 1.
40,5% postingan test berasal dari user yang juga ada di train; sisanya user baru.

**Mode uji coba:** `N_SAMPLE = 5_000` untuk mengecek semua notebook jalan sebelum running final.

### 3.1 Fold cross-validation (dibuat sekali, dipakai semua notebook)

- **5-fold di dalam 40 ribu train**, dibuat sekali di notebook 02, lalu disimpan ke `folds.csv` (`Pid`, `fold`). **[U]**
- Jenis fold yang diusulkan: **5 blok waktu berurutan** (blocked CV di dalam 40 ribu train, diurutkan `Postdate`). **[U]**
  Dasar dari EDA (notebook 01, bagian E3):

  | Skema fold | % postingan validasi yang user-nya ada di fold latih | grup unggahan beruntun yang terpecah antar fold |
  |---|---|---|
  | KFold acak | ±80% | 91% (bocor) |
  | GroupKFold per user | 0% | 0% |
  | **Blok waktu** | **±40%** | **5%** |
  | *kondisi test sebenarnya* | *40,5%* | — |

  Identitas user menjelaskan ±91% variansi label, jadi KFold acak membuat skor CV terlalu optimis dan bobot
  ensemble terlalu mengandalkan fitur user. Blok waktu paling mirip kondisi test dan menghormati drift.
- **Prediksi test = rata-rata 5 model fold.** Semua model menyimpan **OOF** (prediksi 40 ribu train dari fold yang
  tidak dilatih) dan **prediksi test**, dua bahan utama untuk ensemble/stacking.

## 4. Alur notebook & tanggung jawab

| No | Notebook | Isi | Anggota |
|---|---|---|---|
| 00 | `00_download_sampling` | download, sampling, simpan foto + metadata (**selesai**) | — |
| 01 | `01_eda` | EDA (§5) | 1 |
| 02 | `02_preprocessing` | parsing, pembersihan, fitur tabular dasar, fold, **skenario preprocessing** | 1 |
| 03 | `03_feature_extraction` | CLIP gambar & teks, fitur teks, fitur gambar sederhana, cross-modal (jalan sekali, GPU) | 2 |
| 04 | `04_ablation_modality` | **skenario ablasi modalitas** | 2 |
| 05 | `05_imbalance` | **Skenario 1: handling imbalance** | 3 |
| 06 | `06_model_comparison` | **Skenario 2: perbandingan model** (simpan OOF + test) | 4 |
| 07 | `07_ensemble_analysis` | **Skenario 3: ensemble** (wajib) + analisis hasil akhir | 5 |
| app | `app/streamlit_app.py` | demo prediksi | 2 |

Tambahan file kode bersama `common.py`: path Drive/lokal, metrik (SRC, MAE, MAE ekstrem, bootstrap CI), loader fitur
dan fold, fungsi fitur riwayat user yang fold-safe, seed. Dipakai semua notebook supaya hasilnya konsisten.

**Ketergantungan:** 00 → 01, 02 → 03 → (04, 05, 06) → 07 → app. Notebook 04, 05, dan 06 bisa dikerjakan
bersamaan setelah 03 selesai.

## 5. EDA (notebook 01, sudah dibuat; temuan lengkap di bagian K notebook)

Semua di data train (40 ribu), kecuali poin perbandingan train vs test.

1. **Label:** histogram + KDE, skewness, kurtosis, QQ-plot; persentil; rentang ekstrem (10% bawah/atas).
2. **Per kategori:** jumlah postingan dan boxplot label per `Category`, top-20 `Subcategory`/`Concept`,
   uji Kruskal–Wallis (apakah beda antar kategori signifikan).
3. **Waktu:** jumlah postingan dan mean label per bulan (drift), per jam, per hari dalam seminggu; heatmap jam × hari.
4. **User:** distribusi postingan per user (long tail, log-log), variansi label di dalam user vs antar user
   (seberapa besar user menentukan skor), korelasi `photo_count`/`ispro` dengan label.
5. **Missing value:** tabel dan visual per kolom, termasuk representasi kosong yang berbeda-beda (`""`, `"0"`,
   `None`, string `"None"`).
6. **Geo:** proporsi postingan ber-koordinat, peta sebaran, label ber-geo vs tanpa geo.
7. **Teks:** panjang judul (kata), jumlah tag, word cloud tag teratas, label vs jumlah tag, judul kosong vs label.
8. **Gambar:** ukuran asli, rasio aspek, grayscale vs RGB, brightness/colorfulness vs label,
   **grid contoh foto per rentang skor** (rendah, sedang, tinggi).
9. **Korelasi Spearman** fitur numerik vs label (heatmap).
10. **Train vs test temporal:** distribusi label, kategori, dan fitur utama (uji KS), serta proporsi user baru di test.
11. **Cek kualitas:** duplikat `Pid`, gambar rusak, konstanta (`Ispublic`, `Mediastatus` bernilai tunggal → dibuang).

Tiap grafik diberi 1–2 kalimat interpretasi. Interpretasi ini nantinya dipakai di laporan.

## 6. Preprocessing & fitur tabular dasar (notebook 02)

| Langkah | Detail |
|---|---|
| Parsing tipe | `Postdate` → datetime; `Latitude`/`Longitude`/`Geoaccuracy` → float; `photo_firstdatetaken` → datetime |
| Nilai kosong | `""`, `"0"` (pada koordinat), `None`, `"None"` → NaN, plus **flag missing** (`has_geo`, `has_title`, `has_timezone`, `has_user_desc`, `has_location_desc`, `has_pathalias`) |
| Kolom dibuang | konstan (`Ispublic`, `Mediastatus`), ID mentah (`img_filepath`), `photo_firstdate` (hampir selalu kosong) |
| Fitur waktu | jam, hari, bulan, akhir pekan, encoding siklik (sin/cos), indeks hari sejak awal data; jam lokal pakai `timezone_offset` kalau ada |
| Umur akun | `Postdate − photo_firstdatetaken` (hari, di-clip ≥0, log) |
| User | `log(photo_count)`, `ispro`, jumlah postingan user di seluruh metadata 305 ribu (tanpa label, jadi aman), urutan postingan ke-n user |
| Riwayat user (fold-safe) | mean, std, dan count label postingan lain milik user, **hanya dari fold latih**, dengan smoothing (m-estimate). User baru → rata-rata global, count = 0 |
| Kategori | `Category`, `Subcategory`, `Concept`: label/target encoding fold-safe + frekuensi (CatBoost pakai native) |
| Teks dasar | panjang judul (karakter/kata), jumlah tag, judul kosong; pembersihan: lowercase, hapus URL/HTML/simbol |
| Outlier | tergantung varian skenario Anggota 1 (§9.1); default terpilih dipakai notebook lain |
| Scaling | `StandardScaler`/`QuantileTransformer` untuk model neural (fit di fold latih) |

Output: `features/tabular.parquet`, `folds.csv`, dan objek preprocessing (`encoders.pkl`, `scaler.pkl`) untuk Streamlit.

## 7. Ekstraksi fitur multimodal (notebook 03, GPU Colab, jalan sekali)

| Modalitas | Fitur | Dimensi |
|---|---|---|
| Visual | **CLIP ViT-B/16** image embedding (L2-normalized) **[U]** | 512 |
| Visual sederhana | lebar, tinggi, rasio aspek, grayscale, brightness, contrast, colorfulness, sharpness (Laplacian) | ±8 |
| Teks | CLIP text embedding dari `judul + tag` (dipotong 77 token) | 512 |
| Teks | TF-IDF tag → TruncatedSVD (pengganti ringan GloVe di paper) **[U]** | 64 |
| Cross-modal | cosine(CLIP gambar, CLIP teks); cosine(CLIP gambar, `"a photo of {Concept}"`) | 2 |
| Reduksi | PCA pada embedding CLIP (dipakai model pohon dan SMOGN), di-fit di train | 64 / 128 |

- Model GBDT memakai versi PCA, sedangkan model neural memakai embedding penuh. Total ±1.100 dimensi (penuh) atau
  ±250 dimensi (PCA).
- SVD matriks user-item dan location embedding seperti di paper **tidak** dipakai karena data terlalu jarang
  di 50 ribu sampel. Ini ditulis sebagai keterbatasan. **[U]**
- Embedding disimpan sebagai `.npy` per modalitas sejajar dengan urutan `Pid`, supaya ablasi tinggal memilih blok.

## 8. Model (dipakai di Skenario 2 dan 3)

Semua model memakai **Huber loss** (seperti paper), 5 fold yang sama, dan early stopping pada fold validasi.

| Model | Library | Loss Huber | Catatan |
|---|---|---|---|
| CatBoost | `catboost` | `Huber:delta=1.0` | kategori native, GPU |
| LightGBM | `lightgbm` | `objective="huber"` | **model tetap** untuk Skenario Anggota 1, 2, 3 |
| XGBoost | `xgboost` | `reg:pseudohubererror` | GPU (`device="cuda"`) |
| TabNet | `pytorch-tabnet` | `HuberLoss` | |
| MLP co-attention | PyTorch (custom) | `HuberLoss` | tiap modalitas diproyeksikan jadi token, co-attention antar-modalitas, lalu FC + BatchNorm (gabungan MLP co-attention dan CLIP hierarchical predictor di paper) |
| FT-Transformer | PyTorch (`rtdl` atau implementasi ringkas) | `HuberLoss` | |

**Tuning [U]:** Optuna, ±30 trial per model GBDT di fold 0 saja (hemat waktu), lalu parameter terbaik dipakai
untuk 5 fold. Model neural: grid kecil (learning rate, dropout, ukuran hidden). Seed tetap (42).
Semua konfigurasi akhir dicatat di tabel laporan.

## 9. Skenario pengujian (1 anggota = minimal 1 skenario)

Semua skenario dilaporkan dengan metrik yang sama (§1): CV 5-fold (mean ± std) + test (dengan CI 95%).

### 9.1 Anggota 1 — Variasi preprocessing (notebook 02)

Model tetap: LightGBM dengan fitur tabular + teks dasar.

| Varian | Isi |
|---|---|
| A. Outlier dibiarkan | tanpa perlakuan |
| B. Filter IQR | buang baris train yang labelnya di luar `[Q1 − 1,5·IQR, Q3 + 1,5·IQR]` (seperti paper; hanya fold latih) |
| C. Clipping | winsorize fitur numerik berekor panjang (`photo_count`, umur akun, dll.) pada persentil 1–99 |
| D. Split acak vs temporal | model yang sama dievaluasi di split acak 80/20 dan di holdout temporal, untuk menunjukkan seberapa optimis split acak |

Varian terbaik (A/B/C) menjadi default untuk notebook berikutnya.

### 9.2 Anggota 2 — Ablasi modalitas (notebook 04)

Model tetap: LightGBM. Fitur ditambah bertahap:

1. Metadata (waktu, user, kategori, geo, riwayat user)
2. \+ Visual (CLIP gambar PCA + fitur gambar sederhana)
3. \+ Teks (CLIP teks PCA + TF-IDF-SVD + statistik teks)
4. \+ Cross-modal (cosine similarity)

Ditambah 2 baris "tanpa riwayat user" dan "tanpa geo", supaya bisa dibandingkan dengan tabel ablasi paper.
Ditambah grafik feature importance (gain + SHAP) dari model lengkap.

### 9.3 Anggota 3 — Skenario 1: Handling imbalance (notebook 05)

Label padat di 5–10, jadi skor ekstrem jarang dan prediksi cenderung "ke tengah". Model tetap: LightGBM, fitur lengkap.

| Varian | Isi |
|---|---|
| A. Tanpa | baseline |
| B. SMOGN | di fitur PCA (±50 dimensi) dan subsampel, karena SMOGN tidak sanggup di 40 ribu × 1.000+ dimensi |
| C. Binned oversampling | bagi label jadi bin kuantil, gandakan bin 10% terendah/tertinggi (×2/×3) |
| D. LDS (label distribution smoothing) | sample weight = invers kepadatan label yang di-smoothing kernel Gaussian |

Resampling **hanya di fold latih**. Fokus analisis: trade-off MAE ekstrem vs MAE/SRC keseluruhan.

### 9.4 Anggota 4 — Skenario 2: Perbandingan model (notebook 06)

Enam model di §8 dengan fitur lengkap dan fold yang sama. Output: tabel SRC/MAE (CV + test), waktu latih,
plot prediksi vs aktual, serta **OOF + prediksi test tiap model** (`preds/oof_<model>.npy`, `preds/test_<model>.npy`).

### 9.5 Anggota 5 — Skenario 3: Ensemble (wajib, notebook 07)

Dibangun dari OOF Skenario 2.

| Varian | Isi |
|---|---|
| A. Single terbaik | model terbaik dari Skenario 2 |
| B. Simple average | rata-rata semua base model |
| C. Weighted average | bobot ≥0, jumlah = 1, dioptimasi pada OOF (seperti paper) |
| D. Stacking 2-level | meta-model Ridge / ElasticNet / LightGBM dengan input OOF base model |
| E. Context-aware stacking | meta-model dengan input OOF + kategori + statistik user (bobot ensemble bisa berbeda per konteks) |

Meta-model dilatih dengan CV di atas OOF (supaya tidak overfit), lalu diterapkan ke prediksi test.

### 9.6 Analisis hasil (notebook 07, Anggota 5 dibantu semua)

- Tabel ringkasan semua skenario + perbandingan dengan paper.
- Analisis error: per kategori, per rentang label (pola konservatif di ekstrem), user lama vs user baru, per bulan.
- Contoh prediksi paling meleset (foto + judul + skor asli vs prediksi).
- Feature importance dan SHAP model final.

## 10. Output akhir

| Output | Rencana |
|---|---|
| Streamlit | input: upload foto, judul, tag, kategori/konsep, waktu posting, user (pilih user yang ada atau user baru + `photo_count`, `ispro`). Output: **skor**, **perkiraan views/hari** (`2**skor − 1`), **persentil** terhadap dataset, kontribusi fitur. Model: ensemble final atau model tunggal terbaik yang ringan **[U]**. Dijalankan lokal/Colab; model diambil dari Drive (tidak masuk repo publik) **[U]** |
| Laporan | struktur sesuai ketentuan (Pendahuluan … Lampiran: tabel jobdesk + screenshot prototipe) |
| GitHub | repo publik ini: notebook, `common.py`, `app/`, `docs/`. **Tanpa data/model** (ukuran + lisensi SMP Challenge) |
| Drive | folder bersama `fp-datmin` (shortcut di My Drive tiap akun → `MyDrive/fp-datmin/`): `data/sample_50k/`, `features/`, `models/`, `preds/`, `reports/` |
| Referensi | paper HyperFusion (sudah di-ACC) + paper IEEE/ScienceDirect 5 tahun terakhir per topik: popularity prediction, CLIP/multimodal fusion, GBDT/TabNet/FT-Transformer, imbalanced regression, ensemble/stacking. **Belum dikumpulkan** |

**Saran pengembangan** (masuk laporan): pseudo-labeling iteratif pada data test HF seperti di paper, data penuh
305 ribu, SVD embedding user/lokasi, dan fine-tuning CLIP.

## 11. Keputusan yang perlu dikonfirmasi

| # | Keputusan | Usulan | Alternatif |
|---|---|---|---|
| 1 | Ukuran sampel | 50.000 (40k train / 10k test temporal) | lebih kecil/besar |
| 2 | Jenis fold CV | 5 blok waktu berurutan (hasil EDA E3) | KFold acak / GroupKFold per user |
| 3 | Bootstrap CI di test | ya | tidak |
| 4 | Encoder visual & teks | CLIP ViT-B/16 (512-d) | ViT-B/32 (lebih cepat) / ViT-L/14 (lebih kuat, 768-d) |
| 5 | Pengganti GloVe | TF-IDF tag + SVD 64 | GloVe 300-d seperti paper |
| 6 | SVD user/lokasi | tidak dipakai | dicoba di 04 |
| 7 | Model tetap untuk Skenario Anggota 1–3 | LightGBM | CatBoost |
| 8 | Tuning | Optuna 30 trial di fold 0 | tanpa tuning / tuning penuh |
| 9 | Pseudo-labeling | tidak (masuk saran) | dicoba |
| 10 | Model di Streamlit & tempat jalan | ensemble ringan, jalan lokal/Colab, model dari Drive | HF Spaces / Streamlit Cloud (model perlu disimpan privat) |

## 12. Koreksi untuk dokumen rancangan lama (`Rancangan_FP_Datmin_HyperFusion.docx`)

1. Tambahkan 2 skenario (Anggota 1 & 2) serta penanggung jawab Streamlit (ketentuan g, i.1).
2. Sebutkan GitHub sebagai tempat source code; data tetap di Drive.
3. Bagian 3.1 keliru menyebut follower/following/views tersedia → ganti dengan fitur riwayat user.
4. SMOGN perlu PCA/subsampel; Skenario 1 memakai satu model tetap.
5. Fold dibagi sekali dan dipakai bersama (Skenario 2 → 3).
6. Split 70/15/15 diganti 40k train (5-fold CV) / 10k test temporal; pseudo-labeling jadi saran pengembangan.
