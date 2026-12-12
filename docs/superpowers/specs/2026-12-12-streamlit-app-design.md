# Desain aplikasi Streamlit (demo hasil & prediksi popularitas)

Tanggal: 2026-12-12 · Status: disetujui user per bagian (arsitektur, halaman, pengujian), menunggu review spec.

## 1. Tujuan & batasan

- **Untuk apa:** demo langsung saat presentasi ke dosen/asdos (dijalankan di laptop), plus screenshot untuk lampiran
  laporan (ketentuan i.1: "deploy/visualisasi hasil sederhana, mis. Streamlit"). Penanggung jawab: Anggota 2.
- **Fitur utama:** (1) hasil penelitian, (2) jelajah prediksi di data test, (3) prediksi live postingan baru.
- **Prediksi live memakai LightGBM** (model tunggal terbaik, test SRC 0,7354), bukan ensemble 30 model (0,7443):
  ensemble terlalu berat untuk laptop dan rawan beda fitur. Prediksi ensemble ditampilkan hanya untuk data test
  (sudah dihitung di notebook 07). App menyebut ini secara terbuka.
- **Tidak online.** Data & model tidak boleh masuk repo publik (lisensi SMP Challenge + ukuran): bundle disimpan di
  `app/bundle/` (di-ignore git), diambil dari Drive.
- Bahasa UI: Indonesia. Nama anggota di tab skenario: "Anggota 1–5" (satu daftar, mudah diganti).
- Laptop target: Windows, 16 GB RAM, CPU tanpa GPU, Python 3.14.

## 2. Arsitektur

```
Colab: notebooks/08_app_bundle.ipynb ──► MyDrive/datmin/app_bundle.zip ──download──► app/bundle/
                                                                                       │
     app/streamlit_app.py (UI) ◄── app/core.py (muat bundle, bangun fitur, prediksi) ◄── CLIP (HuggingFace)
```

Pendekatan "paket dari Colab" dipilih karena artefak di Drive berupa pickle Colab (pandas 2, sklearn Colab) yang
rawan gagal/berbeda di laptop (pandas 3.1, Python 3.14), dan foto test hanya ada di `images.zip` 4,2 GB.

### 2.1 Notebook 08 (`tools/build/build_nb08.py` → `notebooks/08_app_bundle.ipynb`)

Jalan di Colab (CPU cukup, ±10 menit) lewat `run_all` (ditambahkan ke `RUN`; notebook 00–07 dilewati karena `.done`).
Tidak melatih ulang apa pun; hanya membaca hasil 02–07 dan menulis `MyDrive/datmin/app_bundle/` lalu
`MyDrive/datmin/app_bundle.zip`. Memakai kode bersama `nbcommon.SETUP/LOAD` (sama dengan 04–07).

| File bundle | Sumber | Isi |
|---|---|---|
| `lgbm_fold{0..4}.txt` | `models/06/lightgbm_fold{k}.pkl` | `booster_.save_model(num_iteration=best_iteration_)`; nama fitur & kategori pandas ikut tersimpan |
| `features.json` | config 02/03, `nbcommon` | urutan fitur model, kelompok modalitas (META dipecah: riwayat user / lokasi / lainnya; VISUAL; TEXT; CROSS), level kategori, `USER_M`, `CAT_M`, `T0`, batas skor ekstrem, 101 kuantil label train, nama model & metrik ringkas |
| `transforms.npz` | `models/multimodal_transforms.pkl` | PCA gambar & teks (`mean_`, `components_`), SVD (`components_`), TF-IDF (`vocab`, `idf_`, pola token), nama & embedding prompt Category/Subcategory/Concept |
| `train_rows.parquet` | `base.parquet` | 40k baris train: `Uid, Category, Subcategory, Concept, fold, label` |
| `users.parquet` | `preprocess_full.pkl` + `base.parquet` | per user: statistik riwayat 305k (`count, sum, std, recent5, last, last_ts`), profil (`photo_count, ispro, first_taken_ts, has_user_desc, user_desc_len, has_loc_desc, has_pathalias, tz_offset_h, has_timezone`), aktivitas postingan terakhir di sampel (default form), jumlah postingan di sampel |
| `test_posts.parquet` | `base.parquet`, `preds/*_test.parquet`, `final_test.parquet` | 10k postingan test: `Pid, Uid, judul, tag, kategori, waktu, skor asli, prediksi ensemble akhir, prediksi 6 model, user lama/baru, punya_foto` + semua input mentah yang dibutuhkan form (profil, aktivitas, geo) |
| `photos/{Pid}.jpg` | `sample_50k/images.zip` | ±2.000 postingan test (acak, seed 42), **byte asli** (sisi ≤ 500 px, ±170 MB): dipakai halaman Jelajah & sebagai foto contoh di halaman Coba prediksi |
| `parity.parquet` | `get_split(k, ALL)['test']` | 200 postingan dari `photos/` yang fotonya tidak di-encode ulang di notebook 00, × 5 fold: fitur persis saat training |
| `reports/*.csv` | `reports/` | hasil skenario 02, 04, 05, 06, 07 |

Notebook 08 memvalidasi sendiri: memuat ulang `lgbm_fold*.txt` dengan `lgb.Booster(model_file=…)` dan memastikan
prediksinya pada fitur parity sama dengan model pickle (selisih < 1e-9).

### 2.2 Kode app (`app/`)

| File | Tanggung jawab |
|---|---|
| `core.py` | Fungsi tanpa Streamlit: `load_bundle(path)`, pembersihan teks (salinan persis notebook 02), `tabular_features(post, user, bundle, k)`, `target_encode` per fold, `uh_features`, `ClipEncoder` (lazy load), `clip_features(img_emb, txt_emb, post)`, `build_rows(post, user) → DataFrame 5 baris`, `predict(rows) → skor + kontribusi per modalitas` |
| `streamlit_app.py` | UI 3 halaman; cache bundle (`st.cache_resource`) & CLIP; tidak ada logika fitur |
| `test_parity.py` | uji kesamaan fitur & prediksi (§5) |
| `requirements.txt` | streamlit, lightgbm, torch (CPU), torchvision, transformers, pandas, pyarrow, pillow, plotly, numpy |
| `README.md` | setup: unduh bundle → `app/bundle/`, `pip install -r app/requirements.txt`, `streamlit run app/streamlit_app.py` |

`.gitignore` ditambah `app/bundle/`.

### 2.3 Aturan pembentukan fitur (harus identik dengan training)

Untuk model fold k, satu postingan baru diperlakukan seperti baris **test** model k:

- **Target encoding** (`user_te_*`, `cat_te`, `sub_te`, `concept_te`, `concept_te_count`): fungsi `target_encode`
  notebook 02 dengan referensi = baris train fold ≠ k (dari `train_rows.parquet`).
- **`uh_*`**: dari statistik riwayat 305k user (semua sebelum `T0`); `uh_gap_log = log1p((post_ts − last_ts)/86400)`;
  user tanpa riwayat → `uh_count_log = 0`, `uh_mean = rata-rata global`, sisanya NaN.
- **Tabular lain**: rumus notebook 02 §1–3 (waktu siklik dari UTC, `hour_local` dari `tz_offset_h`, umur akun dari
  `first_taken_ts`, statistik teks dari judul/tag bersih, frekuensi Subcategory/Concept di train, geo NaN bila
  tanpa geotag, kategori sebagai pandas Categorical dengan level train).
- **Aktivitas user** (`user_prev_posts_log`, `has_prev_post`, `days_since_prev_log`, `user_posts_prev_24h`,
  `user_same_text_prev`): input form; default = nilai postingan terakhir user di sampel, user baru = 0/NaN.
- **Foto**: bila sisi terpanjang > 500 px, diperkecil ke 500 px (LANCZOS) dan disimpan ulang JPEG q90 seperti notebook
  00; fitur `orig_w, orig_h, aspect_log2, log_bytes, is_gray` dihitung dari hasil itu.
- **CLIP**: `openai/clip-vit-base-patch16`, CPU fp32; gambar = transform torchvision notebook 03 (Resize 224 bicubic,
  CenterCrop, Normalize); teks = `text_clip` (judul non-kamera + ". " + tag), tokenisasi truncation 77; keduanya
  dinormalisasi L2. Lalu PCA 64 / TF-IDF→SVD 64 / 6 fitur cross-modal dengan rumus notebook 03 §4–5.
- **Prediksi** = rata-rata 5 fold. Kontribusi = `pred_contrib=True` LightGBM, dirata-rata 5 fold, dijumlah per kelompok
  modalitas.

## 3. Halaman

1. **Hasil penelitian** — kartu metrik: SRC & MAE akhir kita (0,7443 / 1,2065) vs paper (0,7324 / 1,2402) + catatan
   beda protokol. Tab per skenario (02 preprocessing, 04 ablasi, 05 imbalance, 06 perbandingan model, 07 ensemble):
   nama anggota, tabel dari CSV, satu grafik plotly, 2–3 kalimat kesimpulan (dari Ringkasan notebook).
2. **Jelajah data test** — filter: Category, user lama/baru, kelompok error (tepat / meleset > 1,5). Grid foto
   (hanya postingan yang punya foto di bundle), pilih satu → detail: foto, judul, tag, kategori, waktu, skor asli vs
   prediksi ensemble (+ perkiraan views/hari), batang prediksi 6 model. Ringkasan di atas grid: SRC/MAE subset terfilter
   (dihitung dari 10k baris).
3. **Coba prediksi** — sumber: "form kosong" (foto wajib di-upload) atau "ambil contoh dari data test" (pilih dari
   postingan yang punya foto di bundle; semua isian & foto terisi otomatis, lalu bisa diubah). Input: foto, judul, tag,
   Category → Subcategory → Concept (berjenjang), tanggal & jam posting (WIB, dikonversi ke UTC), user (cari user yang
   ada / user baru: `photo_count`, `ispro`, punya deskripsi profil), expander "lanjutan" untuk aktivitas user.
   Output: skor, perkiraan views/hari (`2^skor − 1`), persentil terhadap label train, grafik kontribusi per modalitas,
   catatan model live = LightGBM.

## 4. Penanganan error

- Bundle hilang/tidak lengkap → `st.error` berisi langkah setup (README); app berhenti di situ.
- CLIP gagal dimuat (mis. tanpa internet saat pertama kali) → halaman 1 & 2 tetap jalan; halaman 3 menampilkan pesan.
  README menyuruh menjalankan app sekali dengan internet sebelum presentasi (CLIP ter-cache).
- Halaman 3: tombol prediksi nonaktif sampai foto diisi; file bukan gambar → pesan; judul & tag boleh kosong.
- Uid yang tidak ada di bundle → diperlakukan sebagai user baru (dengan keterangan).

## 5. Pengujian

`python app/test_parity.py` (butuh bundle + CLIP), untuk 200 postingan parity × 5 fold, dengan input mentah dari
`test_posts.parquet` dan foto dari `photos/` (persis jalur "ambil contoh dari data test" di halaman 3):

1. Fitur non-CLIP buatan `core.py` = fitur training (selisih ≤ 1e-6; NaN di posisi sama; kategori sama).
2. Fitur dari CLIP (PCA, SVD, cross-modal): korelasi per kolom > 0,99 dan selisih absolut median kecil (beda wajar
   GPU fp16 vs CPU fp32). TF-IDF/SVD dari teks harus identik (≤ 1e-5) karena tidak lewat CLIP.
3. Prediksi `core.predict` vs prediksi test LightGBM notebook 06 untuk postingan itu: SRC > 0,99, MAE selisih < 0,05.

Lalu app dijalankan (`streamlit run`), tiap halaman dicek di browser, dan screenshot diambil untuk lampiran.

## 6. Di luar cakupan

Hosting online, ensemble live, input geotag, penjelasan per fitur individual (hanya per modalitas), autentikasi.
