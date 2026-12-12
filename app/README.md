# Aplikasi Streamlit: prediksi popularitas postingan

Tiga halaman:

1. **Hasil penelitian**: angka akhir vs paper, dan tabel + grafik tiap skenario (02, 04, 05, 06, 07).
2. **Jelajah data test**: 10 ribu postingan test dengan filter, ditambah grid 2.000 foto. Klik satu foto untuk melihat
   skor asli, prediksi ensemble, dan prediksi 6 model.
3. **Coba prediksi**: upload foto baru (atau ambil contoh dari data test), isi judul, tag, kategori, waktu, dan user,
   lalu dapatkan skor, perkiraan views/hari, persentil, dan kontribusi tiap modalitas. Model live = rata-rata 5 model
   LightGBM (notebook 06); ensemble akhir hanya tersedia untuk data test.

## Setup (sekali)

1. Jalankan `notebooks/08_app_bundle.ipynb` di Colab (CPU cukup, ±10 menit). Hasilnya `MyDrive/SEM7/fp-datmin-50k/app_bundle.zip`.
2. Download zip itu, lalu ekstrak **isinya** ke `app/bundle/`, sehingga ada `app/bundle/features.json`,
   `app/bundle/photos/`, dan seterusnya. Folder ini di-ignore git (data berlisensi SMP Challenge).
3. Pasang paket:
   ```
   pip install -r app/requirements.txt
   ```
4. Jalankan app **sekali dengan internet**. Model CLIP yang dipakai notebook 03 (`openai/clip-vit-large-patch14`, ±1,7 GB; nama model dibaca dari `bundle/features.json`) diunduh ke cache
   HuggingFace dan setelah itu dipakai offline.

## Menjalankan

```
streamlit run app/streamlit_app.py
```

Browser terbuka di http://localhost:8501. Kalau presentasi tanpa internet, set dulu `HF_HUB_OFFLINE=1`
(PowerShell: `$env:HF_HUB_OFFLINE=1`) supaya CLIP langsung dibaca dari cache.

## Pengujian

```
python app/test_parity.py   # fitur & prediksi app = training (200 postingan × 5 fold)
python app/test_app.py      # ketiga halaman terbuka tanpa error, prediksi contoh berhasil
```

`test_parity.py` membandingkan fitur yang dihitung app dengan fitur training persis (`bundle/parity.parquet`):
fitur tabular selisih ≤ 1e-6, fitur CLIP korelasi > 0,99 (training memakai GPU fp16, app memakai CPU fp32), dan
prediksi app vs prediksi LightGBM notebook 06 dengan Spearman > 0,99.
Lokasi bundle lain bisa dipakai lewat variabel lingkungan `APP_BUNDLE`.
