# Konteks proyek (handoff dari sesi diskusi sebelumnya)

File ini merangkum sesi diskusi awal (di laptop lain) supaya sesi Claude Code berikutnya tidak mulai dari nol.
Perbarui file ini setiap ada keputusan baru. Bahasa komunikasi dengan user: **Bahasa Indonesia, santai, jelas**.
User masih baru dengan konteks proyek ini (penjelasan dasar sudah diberikan): jelaskan dengan bahasa sederhana.

## 1. Tugas

Final Project mata kuliah Data Mining, **Kelompok 2, 5 orang**. Ketentuan dosen:

- a) Domain: data tidak terstruktur / **multimodal** (mis. citra + teks).
- b) Dataset dari repositori publik (Kaggle, Mendeley, UCI, dll.) atau scraping.
- c) Minimal **1.000 data citra** (5.000 kalau teks).
- d) Boleh deep learning.
- e) Referensi paper 5 tahun terakhir dari jurnal internasional IEEE / ScienceDirect.
  → Paper HyperFusion (ACM MM '25, bukan IEEE/SD) **sudah di-ACC asdos**, ide proyek **sudah diterima**. Tidak perlu diganti.
- f) Wajib semua tahap: EDA, Preprocessing, Training, Uji coba & Evaluasi, Analisis Hasil.
- g) Tiap anggota bertanggung jawab minimal **1 skenario pengujian** (contoh: perbandingan model, variasi preprocessing).
- h) **Skenario wajib: ensemble learning.**
- i) Output: (1) deploy/visualisasi hasil sederhana, mis. **Streamlit**; (2) **laporan**; (3) **source code di GitHub**; (4) HKI (opsional).
- Laporan minimal: Pendahuluan, Tinjauan pustaka, Dataset & metodologi, Skenario pengujian, Hasil & pembahasan,
  Kesimpulan & saran, Daftar pustaka, Lampiran (tabel jobdesk + screenshot prototipe).

## 2. Status saat ini

- [x] Diskusi pemahaman paper, dataset, dan ketentuan.
- [x] Repo GitHub publik: https://github.com/izzudd-in/fp-datmin-hyperfusion (README, .gitignore, file ini).
- [x] Inspeksi data asli di device ini (hasil di §4, "Hasil inspeksi").
- [x] Notebook 00 (download & sampling) dibuat dan sudah diuji pada 1 shard. Download penuh dijalankan di lokal
      (folder `data/` di repo, di-ignore git); setelah selesai, hasilnya di-upload ke Drive.
- [x] Notebook 00 juga sudah dijalankan di Colab → hasil di Drive bersama `fp-datmin` (`MyDrive/fp-datmin/data/sample_50k/`,
      akun Colab beda dengan pemilik folder, akses lewat shortcut). `images.zip` = 4,20 GB.
- [x] `docs/rancangan.md` ditulis (menunggu review user, terutama tabel keputusan §11).
- [x] Notebook 01 EDA dibuat & diuji lokal (builder: `tools/build/build_nb01.py`). Temuan utama: identitas
      user menjelaskan ±91% variansi label → **usulan fold = 5 blok waktu** (±40% user dikenal, sama dengan test);
      Category bergeser musiman train→test (Holiday 20% → 11%); geoacc hanya berarti jika ada geotag.
- [x] Notebook 02 preprocessing selesai & diuji lokal (varian outlier A = tanpa perlakuan; test SRC LightGBM tabular 0,6705).
- [x] Notebook 03–07 ditulis (builder `tools/build/build_nb0X.py`, kode bersama `nbcommon.py`). 03 diuji 500 foto;
      04 diuji sebagian (9 varian lulus) di data kecil; 05–07 hanya cek sintaks (laptop kekurangan RAM). User memilih
      langsung jalan di Colab. Urutan: 02 → 03 (GPU) → 04, 05, 06 (GPU) paralel → 07.
- [x] 02 & 03 sudah dijalankan di Colab (akun teman berbeda). Output 03 di Drive diverifikasi 2026-12-10 (salinan di
      `data/drive_check/`): 50.000 baris, urutan Pid = base, tanpa NaN, embedding ter-normalisasi, Ridge fold 0 SRC
      gambar 0,340 / teks 0,498. **Masalah:** semua folder `reports/figures/0X_*` di Drive kosong (PNG tidak tersimpan);
      `reports/02_scenario_preprocessing.csv` ganda (02 dijalankan 2×).
- [x] Cek Drive 2026-12-10 ±09:45: 04 tabel selesai (test SRC semua fitur 0,7088) tapi belum ada `ablation.png`,
      `shap.png`, `preds/lgbm_all_ablation_*`; 05 selesai (rekomendasi "tanpa", lengkap dengan 4 PNG); 06 sedang jalan.
      PNG hanya ada untuk 01 & 05 (kode savefig identik) → dugaan masalah sinkron Drive karena beberapa runtime
      Colab satu akun jalan bersamaan (folder/pkl jadi ganda).
- [ ] **Berikutnya:** user jalankan 02–07 di Colab, perbaiki error yang muncul, isi ringkasan; lalu Streamlit + laporan.
- [x] 2026-12-10: notebook 00–07, `docs/rancangan.md`, dan CLAUDE.md di-push ke GitHub (commit 5f0ce20). Akun git di device
      ini `kukuhputra08` (sudah jadi collaborator repo `izzudd-in`). `.gitignore` diperluas: `reports/`, `preds/`, `outputs/`,
      checkpoint/model (`*.pth`, `*.ckpt`, `*.h5`, `*.onnx`, `*.safetensors`, `*.bin`) → hasil training tetap di Drive.
- [x] Builder notebook dipindah dari `data/_build/` (ter-ignore) ke `tools/build/` supaya ikut repo. Notebook dibuat ulang
      dengan `python tools/build/build_nb0X.py .` dari root repo; **edit builder-nya, bukan .ipynb langsung**, lalu build ulang.
      Salinan notebook yang sudah dieksekusi (`*_executed.ipynb`) tetap di `data/_build/` (lokal saja, berisi data).
- [ ] Aplikasi Streamlit (belum dibuat).

User ingin **merancang dulu, belum training**. Training dijalankan di **Google Colab Pro** (GPU). User minta **EDA dan
preprocessing benar-benar bagus**, dan **pemilihan/setting model juga solid**. Output kode: **notebook .ipynb**.

## 3. Paper acuan: HyperFusion

Ye dkk., *HyperFusion: Hierarchical Multimodal Ensemble Learning for Social Media Popularity Prediction*, ACM MM '25,
arXiv: https://arxiv.org/abs/2507.00926. Juara 3 SMP Challenge 2025 (Image Track). Repo kode resminya **sudah dihapus**
(anonymous.4open.science → `is_removed`), jadi pipeline dibangun dari nol.

Pipeline:
1. **Fitur:** visual = CLIP image encoder (512-d, opsional PCA); teks = CLIP text + GloVe 300-d (title & tag) + statistik
   teks; spatiotemporal & user = waktu posting, umur akun, koordinat, geo accuracy, riwayat user, SVD pada matriks
   interaksi user-item (user emb 399-d, location emb 400-d); cross-modal = cosine similarity CLIP gambar vs teks.
   Semua di-concat jadi satu vektor.
2. **Preprocessing:** imputasi missing value, filter outlier IQR, normalisasi.
3. **4 base model**, semua pakai Huber loss: CatBoost, TabNet, MLP dengan co-attention, CLIP-based hierarchical predictor (FC + ReLU + BatchNorm).
4. **Ensemble:** 5-fold CV + weighted averaging (bobot dioptimasi di validasi), rata-rata antar-fold.
5. **Pseudo-labeling iteratif** pada data test tak berlabel (threshold τ = μ_conf + α·σ_conf).

Hasil: **SRC 0.7324, MAE 1.2402.** Ablasi (SRC / MAE): w/o Visual 0.6916/1.3503, w/o Metadata 0.7068/1.3441,
w/o Textual 0.7196/1.2663, w/o Geolocation 0.7294/1.2445, w/o Ensemble 0.7253/1.2631, w/o Pseudo Label 0.7287/1.2774,
w/o Filter 0.7249/1.2785, w/o 5-Fold 0.7290/1.2773.
Top feature importance: User ID 8.85, Concept 6.80, Post Count 4.81, Follower Count 4.33, Total Views 3.28,
Photo Count 2.66, Tag Number 2.25. Prediksi model cenderung konservatif di skor ekstrem (rendah/tinggi).

## 4. Dataset: `smpchallenge/SMP-Image` (HuggingFace)

- Gated, **persetujuan otomatis** (isi formulir lisensi di halaman dataset). Butuh token HF (Read).
  Di Colab: simpan sebagai Secret `HF_TOKEN`. **Sudah ter-download di device teman user** (device ini).
- File: `data/train-000xx.parquet` 49 shard (±25,6 GB, **305.613 baris berlabel**);
  `data/test-000xx.parquet` 29 shard (±14,9 GB, 180.581 baris, **label = -1 / disembunyikan**). Gambar tertanam di parquet.
- 26 kolom: `image`, `Uid`, `Pid`, `img_filepath`, `label` (float), `Postdate` (string unix ts), `Longitude`, `Latitude`,
  `Geoaccuracy`, `Category`, `Subcategory`, `Concept`, `Alltags` (dipisah spasi), `Title`, `Mediatype`, `Mediastatus`,
  `Pathalias`, `Ispublic`, `photo_count` (float), `ispro` (float), `timezone_offset`, `photo_firstdate`,
  `photo_firstdatetaken`, `timezone_id`, `user_description`, `location_description`. Hampir semua bertipe string.
- Label: `log2(views / hari + 1)`. Mean train ≈ 6,41 (std 2,47); unimodal, right-skewed, padat di 5–10.
- **Tidak ada kolom follower, following, maupun views user** (padahal masuk top-5 di paper). Pengganti yang disepakati:
  fitur riwayat popularitas user (rata-rata label postingan lain milik user, dihitung fold-safe) + post count per user.
  Tulis sebagai keterbatasan di laporan. Hasil kita kemungkinan di bawah angka paper, dan itu wajar.
- Lokasi sangat sparse (hanya ±6–10% postingan punya koordinat). Kategori level-1 timpang.
- Data, fitur, dan model **tidak boleh di-commit** (ukuran + lisensi SMP Challenge); simpan di Google Drive.

### Hasil inspeksi data di device ini (2026-12-10)

- `D:\FP DATA MINING\` berisi **format asli SMP Challenge (JSON)**, bukan parquet HF: `train_allmetadata_json.zip`
  (metadata + `train_label.txt`, tanpa foto) dan data test (JSON + `SMP_test_images.zip`). **Foto train tidak ada**,
  jadi foto diambil dari parquet HF.
- Parquet HF dan JSON **identik**: urutan baris sama (shard 0 = baris 0–6652 di JSON), `Pid`/label/`Postdate`/path sama.
  Karena itu sampling dihitung dari JSON (salinannya di `data/raw_meta/`). Membaca kolom metadata dari parquet lewat
  HTTP terlalu lambat (±5 menit/shard).
- Parquet: 49 shard train, ±6.650 baris/shard, 67 row group/shard. `image` = struct {bytes, path}. Semua shard
  memuat ≥900 baris sampel, jadi semua shard harus di-download (±1 jam di internet rumah, ±6,5 MB/s).
- Nilai kosong: `Longitude` = `""`, `Latitude`/`Geoaccuracy` = `"0"` (±88% kosong); `timezone_*`,
  `photo_firstdate` (hampir selalu), `user_description`, `location_description` = `None`; `Pathalias` berisi string
  `"None"`; ada `Title` `""`. Karakter non-ASCII di judul hilang di sumber (mis. "Bayern Mnchen").
- Rentang `Postdate` 28 Feb 2015 – 29 Feb 2016. Foto asli kecil (sisi terpanjang ≤500 px, hampir semua RGB JPEG),
  jadi disimpan byte aslinya tanpa resize.
- Sampel 50k (`np.linspace` di urutan waktu ≈ setiap baris ke-6,1): train 28 Feb 2015 – 17 Jan 2016, test
  17 Jan – 29 Feb 2016 (data makin padat di akhir periode); 14.353 user, 5.624 punya ≥2 postingan, 40,5% postingan
  test berasal dari user yang juga ada di train.
- Notebook `notebooks/00_download_sampling.ipynb` → `data/sample_50k/` (`sample_index.csv`, `metadata.parquet`,
  `images/`, `images.zip`). Bisa dijalankan di lokal maupun di Colab, dan bisa dilanjutkan kalau terputus (`_parts/`).

## 5. Keputusan & usulan

Status: **[S]** = disepakati user, **[U]** = usulan Claude (belum dikonfirmasi eksplisit, konfirmasi saat menulis rancangan).

- **[S]** Pakai sebagian data saja (data penuh terlalu lama). Detail ukuran:
  **[U]** 50.000 postingan dari split **train** (berlabel): urutkan berdasarkan `Postdate` → ambil **setiap baris ke-6**
  (sampling sistematis) → **40.000 terlama = train**, **10.000 terbaru = test** (temporal split, menangkap concept drift).
  Mode uji coba 5.000 baris (pengaturan `N_SAMPLE` di notebook). Alasan: test 1.000 baris terlalu noisy (SRC ±0,03 vs ±0,01
  di 10 ribu), fitur user jadi tidak berguna kalau sampel terlalu tipis, dan deep learning overfit di data kecil.
- **[S]** Split test HF **tidak dipakai** untuk evaluasi (label -1). Semua SRC/MAE dari temporal holdout di atas.
- **[S]** Boleh pakai beberapa model deep learning (Colab Pro).
- **[S]** Repo publik; output notebook .ipynb; data di Drive.
- **[U]** Pseudo-labeling di-skip (butuh ekstraksi CLIP 180 ribu foto test, gain di paper hanya +0,004 SRC). Tulis sebagai saran.
- **[U]** 5-fold CV di dalam 40 ribu train. Split + fold **dibuat sekali** (notebook 02) dan dipakai semua notebook.
- **[U]** Struktur notebook (satu per tahap/anggota) + `common.py` (path, metrik SRC/MAE, loader fitur & fold):

  | No | Notebook | Anggota |
  |---|---|---|
  | 00 | download & sampling (simpan metadata + foto 50k yang sudah di-resize ke Drive) | - |
  | 01 | EDA | 1 |
  | 02 | preprocessing + skenario preprocessing | 1 |
  | 03 | ekstraksi fitur (jalan sekali) | 2 |
  | 04 | skenario ablasi modalitas | 2 |
  | 05 | skenario 1: imbalance | 3 |
  | 06 | skenario 2: perbandingan model (simpan OOF + prediksi test) | 4 |
  | 07 | skenario 3: ensemble + analisis hasil | 5 |
  | app | Streamlit | 2 |

- **[U]** Skenario & jobdesk (rancangan teman user awalnya hanya punya 3 skenario untuk 5 orang, jadi melanggar poin g):

  | Anggota | Tahap | Skenario | Varian |
  |---|---|---|---|
  | 1 | EDA & preprocessing | Variasi preprocessing | outlier: dibiarkan / IQR / clipping; split: acak / temporal |
  | 2 | Ekstraksi fitur + Streamlit | Ablasi modalitas | metadata → + visual → + teks → + cross-modal |
  | 3 | Handling imbalance | Skenario 1 | tanpa / SMOGN / binned oversampling ekstrem / LDS; **model tetap LightGBM** |
  | 4 | Pemodelan | Skenario 2 | CatBoost, LightGBM, XGBoost, TabNet, MLP co-attention, FT-Transformer (Huber loss) |
  | 5 | Ensemble, analisis, laporan | Skenario 3 (wajib) | single terbaik / weighted avg / 2-level stacking (Ridge/ElasticNet/LGBM) / context-aware stacking (OOF + kategori + statistik user) |

  Metrik semua skenario: SRC, MAE, plus MAE di 10% skor terendah & tertinggi.

## 6. Catatan teknis penting

- **Leakage:** fitur target-encoding user (rata-rata label user) wajib dihitung hanya dari fold latih. User di test yang
  tidak muncul di train → fallback ke rata-rata global + count = 0.
- Skenario 2 & 3 wajib memakai **fold yang sama persis** (stacking dibangun dari OOF Skenario 2).
- Resampling (SMOGN/oversampling) hanya pada fold latih, tidak pada validasi/test.
- **SMOGN** tidak sanggup di 40 ribu × ±1.500 dimensi; jalankan di fitur hasil PCA atau subsampel.
- Huber loss: CatBoost `Huber:delta=1.0`, LightGBM `objective="huber"`, XGBoost `reg:pseudohubererror`.
- Sampling sistematis butuh `Postdate` dari seluruh 305 ribu baris; baca kolom metadata saja (tanpa `image`) dulu,
  baru ambil gambar untuk baris terpilih. Di Colab, simpan raw parquet di `/content` (bukan Drive).
- Streamlit perlu artefak inferensi tersimpan: model CLIP yang sama, PCA, scaler, encoder, model final; serta harus
  menangani user baru. Output: skor, perkiraan views/hari (`2**skor - 1`), persentil terhadap dataset.
- Usulan cakupan EDA: distribusi label (skew/kurtosis), per kategori/konsep, tren bulanan (drift), postingan per user
  (long tail) & variansi per user, missing value per kolom, cakupan geo (peta), panjang teks & jumlah tag, ukuran/rasio
  gambar, grid contoh foto per rentang skor, korelasi Spearman fitur numerik vs label, perbandingan distribusi train vs
  test temporal, cek duplikat `Pid`.
- Usulan preprocessing: parsing tipe (string → angka/datetime), `""` → NaN + flag missing, fitur waktu (jam, hari,
  bulan, encoding siklik), umur akun (`Postdate - photo_firstdate`), pembersihan teks (lowercase, URL/HTML), encoding
  kategori, penanganan outlier (varian Skenario Anggota 1), scaling untuk model neural.

## 7. Langkah pertama di device ini

Data sudah ada di sini, jadi **periksa langsung formatnya** (cukup kolom metadata, plus 1 contoh gambar) sebelum menulis rancangan:
- Lokasi file parquet (download manual atau cache `~/.cache/huggingface/hub/datasets--smpchallenge--SMP-Image/`).
- Schema parquet, jumlah row group per file.
- Representasi nilai kosong (`""` / NaN / `"0"`) per kolom.
- Format `Postdate`, `timezone_offset`, `photo_firstdate`, `photo_firstdatetaken`, `Geoaccuracy`, dan pemisah `Alltags`.
- Ukuran & mode contoh gambar.
- Rentang `Postdate` (min/max) per shard: apakah shard sudah urut waktu?
- Berapa user yang masih punya ≥2 postingan pada sampel 50 ribu (setiap baris ke-6)?

## 8. Koreksi untuk dokumen rancangan teman user (`Rancangan_FP_Datmin_HyperFusion.docx`, tidak di repo)

1. Tambah 2 skenario (Anggota 1 & 2) dan penanggung jawab Streamlit (poin g, i.1).
2. Sebut GitHub sebagai tempat source code; data tetap di Drive.
3. Bagian 3.1 keliru menyebut follower/following/views tersedia → ganti dengan fitur riwayat user.
4. SMOGN perlu PCA/subsampel; Skenario 1 pakai satu model tetap.
5. Fold harus dibagi sekali dan dipakai bersama (Skenario 2 → 3).
6. Split 70/15/15 diganti 40k train (5-fold CV) / 10k test temporal; pseudo-labeling jadi saran pengembangan.
