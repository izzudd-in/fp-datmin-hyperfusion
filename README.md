# FP Data Mining — Prediksi Popularitas Postingan Media Sosial Multimodal

Final Project Data Mining Kelompok 2. Memprediksi skor popularitas foto Flickr
(`label = log2(views/hari + 1)`) dari gambar, teks (judul & tag), waktu/lokasi, dan info user.
Paper acuan: **HyperFusion** (Ye dkk., ACM MM '25) — https://arxiv.org/abs/2507.00926

> Status: **rancangan**. Notebook belum dibuat.

## Dataset

[smpchallenge/SMP-Image](https://huggingface.co/datasets/smpchallenge/SMP-Image) (gated, persetujuan otomatis).

1. Login HuggingFace → buka halaman dataset → isi formulir lisensi → Submit.
2. Settings → Access Tokens → buat token **Read**.
3. Di Colab: panel 🔑 **Secrets** → tambah `HF_TOKEN` → aktifkan *Notebook access*.

Data, fitur, dan model **tidak** di-commit ke repo ini (ukuran ±40 GB + lisensi SMP Challenge).
Semua disimpan di Google Drive bersama.

## Skema data

- Sumber: split **train** HF (305.613 postingan berlabel). Split test HF tidak dipakai (label `-1`).
- Urutkan berdasarkan `Postdate` → ambil **setiap baris ke-6** → **50.000** postingan.
- **40.000 terlama = train** (5-fold CV di dalamnya), **10.000 terbaru = test** (temporal split).
- Mode uji coba: 5.000 postingan, untuk cek semua notebook jalan sebelum running final.
- Metrik: **SRC** (Spearman, ↑) dan **MAE** (↓), ditambah MAE pada 10% skor terendah/tertinggi.

## Rencana notebook

| Urutan | Notebook | Anggota |
|---|---|---|
| 00 | download & sampling | — |
| 01 | EDA | 1 |
| 02 | preprocessing + skenario preprocessing | 1 |
| 03 | ekstraksi fitur (CLIP, teks, user, lokasi) | 2 |
| 04 | skenario ablasi modalitas | 2 |
| 05 | skenario 1: handling imbalance | 3 |
| 06 | skenario 2: perbandingan model | 4 |
| 07 | skenario 3: ensemble + analisis hasil | 5 |
| app | Streamlit | 2 |

## Skenario pengujian

| Anggota | Skenario | Varian |
|---|---|---|
| 1 | Preprocessing | outlier: dibiarkan / IQR / clipping; split: acak / berdasarkan waktu |
| 2 | Ablasi modalitas | metadata → + visual → + teks → + kemiripan gambar-teks |
| 3 | Handling imbalance | tanpa / SMOGN / oversampling skor ekstrem / LDS (model tetap: LightGBM) |
| 4 | Perbandingan model | CatBoost, LightGBM, XGBoost, TabNet, MLP co-attention, FT-Transformer |
| 5 | Ensemble (wajib) | model tunggal / weighted average / stacking / context-aware stacking |
