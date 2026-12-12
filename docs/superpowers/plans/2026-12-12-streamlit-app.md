# Aplikasi Streamlit — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** App Streamlit lokal (3 halaman: Hasil, Jelajah data test, Coba prediksi) yang membaca bundle dari Colab dan memprediksi postingan baru dengan 5 model LightGBM fold, fitur identik dengan training.

**Architecture:** Notebook 08 (Colab) mengekspor artefak ke format portabel (`app_bundle.zip`); `app/core.py` berisi semua logika fitur & prediksi tanpa Streamlit; `app/streamlit_app.py` hanya UI. Kesamaan fitur dibuktikan `app/test_parity.py` terhadap fitur training 200 postingan × 5 fold.

**Tech Stack:** Python 3.14, streamlit 1.68, lightgbm, torch 2.15 (CPU) + torchvision 0.29, transformers 5.27, pandas, pyarrow, pillow, plotly.

**Spec:** `docs/superpowers/specs/2026-12-12-streamlit-app-design.md`

## Global Constraints

- Prediksi live = rata-rata 5 `lgb.Booster` fold LightGBM "semua fitur" notebook 06; ensemble hanya untuk data test (kolom `pred_final`).
- Fitur untuk model fold k = perlakuan baris **test** model k (target encoding dari train fold ≠ k).
- CLIP `openai/clip-vit-base-patch16`, CPU fp32, transform torchvision notebook 03, L2-norm.
- Foto > 500 px sisi terpanjang → `thumbnail((500, 500), LANCZOS)` + JPEG q90 (notebook 00); fitur gambar dari hasilnya.
- Waktu input WIB (UTC+7) → disimpan sebagai unix UTC.
- `app/bundle/` di-ignore git; tidak ada data/model di repo.
- UI berbahasa Indonesia; nama anggota "Anggota 1".."Anggota 5" di satu konstanta `MEMBERS`.
- Notebook dibuat lewat builder (`tools/build/build_nb08.py`), bukan diedit langsung. Tidak ada commit/push tanpa permintaan user.

## Review Focus

1. Foto upload besar / PNG ber-alpha / grayscale / EXIF berputar → harus jadi JPEG RGB ≤ 500 px, `is_gray` = 1 hanya untuk mode `L` asli (test di Task 2).
2. User baru atau Uid tidak ada di bundle → fallback rata-rata global, count 0, statistik lain NaN (test di Task 2).
3. Judul & tag kosong → `text_clip` kosong; TF-IDF harus vektor nol, bukan NaN (test di Task 3).
4. Tanggal posting sebelum postingan riwayat terakhir user → `uh_gap_log` dijepit ke 0, bukan NaN/negatif (test di Task 2).
5. Concept yang tidak ada di train → `concept_te` = `sub_te`, `concept_freq` = 0 (test di Task 2).

---

### Task 1: Notebook 08 pembuat bundle

**Files:**
- Create: `tools/build/build_nb08.py` → `notebooks/08_app_bundle.ipynb`
- Modify: `tools/build/build_run_all.py` (tambah `'08_app_bundle'` di akhir `RUN`), `.gitignore` (tambah `app/bundle/`)

**Interfaces:**
- Produces (isi `MyDrive/datmin/app_bundle/`, di-zip ke `MyDrive/datmin/app_bundle.zip`):
  - `lgbm_fold{k}.txt` — `pickle.load(models/06/lightgbm_fold{k}.pkl).booster_.save_model(path, num_iteration=m.best_iteration_)`
  - `features.json` — `{"feature_names": [...257, urutan booster], "groups": {"riwayat user": USER_HIST, "lokasi": GEO, "metadata lainnya": META−USER_HIST−GEO, "visual": VISUAL, "teks": TEXT, "cross-modal": CROSS}, "cat_levels": cfg.cat_levels, "user_m": 1.0, "cat_m": 20.0, "t0": int, "low_thr", "high_thr", "label_quantiles": [101 kuantil label train], "uh_global_mean": float, "model_names": [6 nama notebook 06]}`
  - `transforms.npz` — `pca_img_mean, pca_img_comp, pca_txt_mean, pca_txt_comp, svd_comp, tfidf_vocab (str array, urut indeks), tfidf_idf, prompt_{Category,Subcategory,Concept}_names, prompt_{...}_emb`
  - `train_rows.parquet` — `Uid, Category, Subcategory, Concept, fold, label`
  - `users.parquet` — index `Uid`; profil (`photo_count, ispro, photo_firstdatetaken, has_user_desc, user_desc_len, has_loc_desc, has_pathalias, tz_offset_h, has_timezone`) + aktivitas postingan terakhir di sampel (`user_prev_posts, user_posts_prev_24h, days_since_prev, user_same_text_prev`) + `uh_count, uh_sum, uh_std, uh_recent5, uh_last, uh_last_ts` (NaN/0 bila tanpa riwayat) + `n_train_posts`
  - `test_posts.parquet` — index `Pid`; `Uid, post_ts, Title, Alltags, Category, Subcategory, Concept, is_video, lat, lon, geoacc, label, pred_final, pred_{6 model}, user_lama, has_photo` + kolom profil & aktivitas seperti `users` (nilai baris itu sendiri)
  - `photos/{Pid}.jpg` — byte asli dari `images.zip` untuk 2.000 Pid test (`rng = np.random.default_rng(42)`)
  - `parity.parquet` — 200 Pid dari `photos/` dengan `img_reencoded == False`; kolom `Pid, fold` + 257 fitur dari `get_split(k, ALL)['test'][0]`
  - `reports/{02_scenario_preprocessing,04_ablation,05_imbalance,06_models,07_ensemble}.csv`

- [ ] **Step 1: Tulis builder** memakai pola builder lain (`md()`/`code()`, `nbcommon.SETUP` dengan `NB_NAME = '08_app_bundle'` + `nbcommon.LOAD`). Raw `Title, Alltags, photo_firstdatetaken, Mediatype, img_reencoded` diambil dari `sample_50k/metadata.parquet`. Foto: dari `/content/sample_50k/images` bila ada, kalau tidak langsung dari `images.zip` (`images/{Pid}.jpg`).
- [ ] **Step 2: Validasi di dalam notebook** (sel terakhir sebelum zip): (a) `lgb.Booster(model_file=…).predict(X_parity_k)` vs model pickle: selisih maks < 1e-9; (b) rata-rata 5 booster pada fitur test penuh = `preds/lightgbm_test.parquet` (selisih < 1e-6); (c) jumlah file `photos/` = 2.000, parity = 1.000 baris; (d) tidak ada Pid parity tanpa foto.
- [ ] **Step 3: Build & cek sintaks**
  Run: `python tools/build/build_nb08.py . && python tools/build/build_run_all.py .` lalu `ast.parse` semua sel kode.
  Expected: `wrote …08_app_bundle.ipynb`, tanpa SyntaxError.
- [ ] **Step 4: User upload `08_app_bundle.ipynb` + `run_all.ipynb` ke `MyDrive/datmin/notebooks/`, Run all di Colab (CPU cukup).**
  Expected: `runs/08_app_bundle.done`, `MyDrive/datmin/app_bundle.zip` ada. Lalu unduh zip lewat browser → ekstrak ke `app/bundle/`.

### Task 2: `app/core.py` — fitur non-CLIP

**Files:**
- Create: `app/core.py`, `app/test_parity.py`

**Interfaces:**
- Produces:
  - `load_bundle(path: Path = BUNDLE_DIR) -> Bundle` (dataclass: `models: list[lgb.Booster]`, `feat: dict`, `tf: dict[str, np.ndarray]`, `train: pd.DataFrame`, `users: pd.DataFrame`, `test: pd.DataFrame`, `photo_dir: Path`); raise `BundleError(pesan)` bila file hilang.
  - `clean_text(s) -> str`, `clean_tags(s) -> list[str]` — salinan persis notebook 02 §2 (`URL_RE, HTML_RE, DECOR_RE, CAMERA_RE`).
  - `text_fields(title: str, tags: str) -> dict` → `title_clean, text_clip, n_tags, title_words, title_chars, has_title, camera_title, title_has_url`.
  - `prepare_photo(raw: bytes) -> tuple[bytes, dict]` → (JPEG/bytes asli yang dipakai CLIP, `{orig_w, orig_h, aspect_log2, log_bytes, is_gray}`). Byte asli dipakai apa adanya bila sisi ≤ 500, JPEG, RGB (aturan notebook 00).
  - `profile_of(uid, b) -> dict`, `activity_of(uid, b) -> dict` (default user baru: `photo_count=NaN→form`, aktivitas 0/NaN).
  - `base_features(post: dict, profile: dict, activity: dict, photo_meta: dict, b) -> dict` — semua fitur yang tidak bergantung fold & CLIP (waktu, profil, aktivitas, teks, geo, gambar, frekuensi, kategori, `uh_*`).
  - `fold_features(post: dict, b, k: int) -> dict` — 9 kolom target encoding (fungsi `target_encode` notebook 02, ref = `b.train[b.train.fold != k]`).
  - `post` dict: `post_ts:int, title:str, tags:str, Category, Subcategory, Concept:str, uid:str|None, is_video:int, lat, lon, geoacc: float`.

- [ ] **Step 1: Tulis tes yang gagal** di `app/test_parity.py` (skrip biasa dengan `assert`, `python app/test_parity.py`):
  - `check_tabular()`: untuk tiap baris `parity.parquet`, bangun `post/profile/activity` dari `test_posts.parquet`, `photo_meta` dari `prepare_photo(photos/{Pid}.jpg)`, gabungkan `base_features | fold_features(k)`; untuk semua kolom non-CLIP: `np.allclose(app, ref, atol=1e-6, equal_nan=True)`; kategori sama.
  - `check_edge_cases()`: (a) `prepare_photo` PNG RGBA 4000×3000 → JPEG, `max(w,h) == 500`, `is_gray == 0`; PNG mode `L` → `is_gray == 1`; (b) `fold_features` dengan `uid=None` → `user_te_count == 0`, `user_te_mean == mean label ref`, `user_te_std` NaN; `base_features` → `uh_count_log == 0`, `uh_mean == uh_global_mean`; (c) `post_ts` < `uh_last_ts` user → `uh_gap_log == 0`; (d) Concept `'__baru__'` → `concept_te == sub_te`, `concept_freq == 0`.
- [ ] **Step 2: Jalankan** `python app/test_parity.py` → Expected: gagal (`ModuleNotFoundError: core` / fungsi belum ada).
- [ ] **Step 3: Implementasi** fungsi di atas. Rumus persis notebook 02 §1–3, §4.1 (`uh_*` dengan `max(0, gap)`), §5; umur akun memakai aturan validitas §1.1 (`pd.to_datetime(errors='coerce')`, tahun ≥ 1990, bukan `2000-01-01 00:00:0x`, ≤ waktu posting; `.days` dibulatkan ke bawah).
- [ ] **Step 4: Jalankan** `python app/test_parity.py` → Expected: `check_tabular OK (1000 baris)`, `check_edge_cases OK`.

### Task 3: CLIP, fitur multimodal, prediksi

**Files:**
- Modify: `app/core.py`, `app/test_parity.py`

**Interfaces:**
- Consumes: `load_bundle`, `text_fields`, `prepare_photo`, `base_features`, `fold_features` (Task 2).
- Produces:
  - `class ClipEncoder: __init__(self, name: str = 'openai/clip-vit-base-patch16'); image(jpeg: bytes) -> np.ndarray[512]; text(s: str) -> np.ndarray[512]` (L2-norm, fp32 CPU, `torch.no_grad`).
  - `tfidf_svd(text_clip: str, b) -> np.ndarray[64]` (token `[^\s.,]+` pada teks lowercase, tf sublinear `1+log(c)`, × idf, L2-norm bila norma > 0, lalu `@ svd_comp.T`).
  - `multimodal_features(img: np.ndarray, txt: np.ndarray, text_clip: str, post: dict, b) -> dict` — `img_pca_*, txt_pca_*, tag_svd_*` + 6 cross-modal (rumus notebook 03 §4).
  - `build_rows(post, profile, activity, photo_raw: bytes, b, clip) -> pd.DataFrame` (5 baris, kolom = `b.feat['feature_names']`, kategori `pd.Categorical(levels=cat_levels)`).
  - `predict(rows, b) -> dict`: `score` (rata-rata 5 booster, baris k ke booster k), `views_per_day = 2**score - 1`, `percentile` (posisi di `label_quantiles`, 0–100), `contrib: dict[grup, float]` (rata-rata `pred_contrib=True`, dijumlah per `groups`), `base_value`.

- [ ] **Step 1: Tambah tes yang gagal**: `check_multimodal()` — untuk parity: kolom `tag_svd_*` selisih ≤ 1e-5; tiap kolom `img_pca_*/txt_pca_*` dan cross-modal korelasi Pearson > 0,99 terhadap referensi; `tfidf_svd('') == zeros(64)`. `check_predict()` — `predict(build_rows(...))['score']` untuk 200 Pid vs `test_posts.pred_lightgbm`: Spearman > 0,99 dan MAE selisih < 0,05; jumlah `contrib` + `base_value` ≈ `score` (atol 1e-6).
- [ ] **Step 2: Jalankan** → Expected: gagal (`ClipEncoder` belum ada).
- [ ] **Step 3: Pasang dependensi & implementasi.** `pip install --user streamlit torch torchvision transformers` (Windows: wheel CPU). Implementasi fungsi di atas.
- [ ] **Step 4: Jalankan** `python app/test_parity.py` → Expected: keempat check `OK`, dicetak korelasi minimum & MAE selisih.

### Task 4: UI Streamlit

**Files:**
- Create: `app/streamlit_app.py`, `app/test_app.py`

**Interfaces:**
- Consumes: semua fungsi publik `core` (Task 2–3).
- Produces: halaman dipilih lewat `st.sidebar.radio("Halaman", ["Hasil penelitian", "Jelajah data test", "Coba prediksi"])`; `load_bundle` & `ClipEncoder` dibungkus `st.cache_resource`.

- [ ] **Step 1: Tulis tes yang gagal** `app/test_app.py` (`streamlit.testing.v1.AppTest`, timeout 300 s): untuk tiap halaman `at.sidebar.radio[0].set_value(p).run()` → `not at.exception`; halaman Coba prediksi: pilih sumber "Ambil contoh dari data test", klik tombol "Prediksi" → `at.metric` berisi label "Skor popularitas" dan tidak ada exception.
- [ ] **Step 2: Jalankan** `python app/test_app.py` → Expected: gagal (file app belum ada).
- [ ] **Step 3: Implementasi** 3 halaman sesuai spec §3: Hasil (kartu metrik 0,7443/1,2065 vs 0,7324/1,2402, tab 02/04/05/06/07 dengan `MEMBERS`, tabel CSV, satu grafik plotly, kesimpulan singkat); Jelajah (filter Category / user lama-baru / |error| > 1,5, metrik SRC-MAE subset dari 10k baris, grid foto 4 kolom dengan paging 24/halaman, detail + batang prediksi 6 model); Coba prediksi (sumber kosong/contoh, Category→Subcategory→Concept dari `b.train`, tanggal ≥ 17 Jan 2016 & jam WIB, user ada (selectbox Uid berlabel jumlah postingan) / user baru (`photo_count`, `ispro`, deskripsi profil opsional), expander aktivitas, tombol "Prediksi" nonaktif tanpa foto, output metrik "Skor popularitas", views/hari, persentil, grafik kontribusi, keterangan model live). Bundle hilang → `st.error` + `st.stop()`; CLIP gagal → pesan di halaman 3 saja.
- [ ] **Step 4: Jalankan** `python app/test_app.py` → Expected: `test_app OK`.

### Task 5: Setup, uji manual, dokumentasi

**Files:**
- Create: `app/requirements.txt`, `app/README.md`
- Modify: `CLAUDE.md` (status), `docs/rancangan.md` (baris Streamlit: bundle dari notebook 08)

- [ ] **Step 1: Tulis `requirements.txt`** (streamlit, lightgbm, torch, torchvision, transformers, pandas, pyarrow, pillow, plotly, numpy) dan `README.md` (unduh `app_bundle.zip` → ekstrak ke `app/bundle/`; `pip install -r app/requirements.txt`; jalankan sekali dengan internet agar CLIP ter-cache; `streamlit run app/streamlit_app.py`; `python app/test_parity.py`).
- [ ] **Step 2: Jalankan app** `streamlit run app/streamlit_app.py --server.headless true` di background; buka `http://localhost:8501` di Chrome; cek ketiga halaman, satu prediksi contoh & satu upload foto; ambil screenshot tiap halaman ke `data/drive_check/app_screens/`.
  Expected: tanpa error di halaman maupun di log terminal.
- [ ] **Step 3: Perbarui `CLAUDE.md`** (status Streamlit + cara menjalankan) dan `docs/rancangan.md`.
