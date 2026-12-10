"""Builds draft notebooks 02-07 (config cell + outline only). Run: python build_drafts.py <repo_root>"""
import sys
from pathlib import Path
import nbformat as nbf

CONFIG = r'''
import os, sys
from pathlib import Path

# ---------------- Pengaturan ----------------
N_SAMPLE   = 50_000
SEED       = 42
DRIVE_ROOT = '/content/drive/MyDrive/fp-datmin'
# --------------------------------------------

IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    if not Path(DRIVE_ROOT).exists():
        raise FileNotFoundError(f'{DRIVE_ROOT} tidak ditemukan: buat shortcut folder bersama di My Drive dulu.')
    DATA_DIR = Path(DRIVE_ROOT) / 'data'
else:
    ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
    DATA_DIR = ROOT / 'data'

SAMPLE_DIR = DATA_DIR / f'sample_{N_SAMPLE // 1000}k'
FEAT_DIR   = DATA_DIR / 'features'
MODEL_DIR  = DATA_DIR / 'models'
PRED_DIR   = DATA_DIR / 'preds'
REPORT_DIR = DATA_DIR / 'reports'
for d in (FEAT_DIR, MODEL_DIR, PRED_DIR, REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)
print('DATA_DIR:', DATA_DIR)
'''

GPU_CHECK = r'''
import subprocess
try:
    print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout or 'GPU tidak terdeteksi')
except FileNotFoundError:
    print('GPU tidak terdeteksi (Runtime → Change runtime type → GPU)')
'''

NOTEBOOKS = [
    ('02_preprocessing', 'Preprocessing + Skenario Variasi Preprocessing', 'Anggota 1', 'CPU', [
        'Parsing tipe & penyeragaman nilai kosong (NaN + flag `has_*`)',
        'Pembersihan teks (judul, tag, deskripsi user: lowercase, URL, HTML, judul nama file kamera)',
        'Fitur waktu, umur akun (tanggal tidak valid → NaN), atribut user',
        'Fold CV: 5 blok waktu di 40 ribu train → `folds.csv`',
        'Fitur riwayat user & target encoding kategori (fold-safe)',
        'Skenario: outlier dibiarkan / filter IQR / clipping; split acak vs temporal (model tetap LightGBM)',
        'Simpan `features/tabular.parquet` + objek preprocessing untuk Streamlit',
    ]),
    ('03_feature_extraction', 'Ekstraksi Fitur Multimodal', 'Anggota 2', 'GPU', [
        'Unzip foto ke `/content`',
        'CLIP image embedding (512-d)',
        'CLIP text embedding "judul + tag" (dengan prioritas karena batas 77 token)',
        'TF-IDF tag → SVD',
        'Fitur visual sederhana (opsional)',
        'Cross-modal: cosine gambar–teks, gambar–Concept',
        'PCA embedding (fit di train) → simpan `.npy` per modalitas',
    ]),
    ('04_ablation_modality', 'Skenario Ablasi Modalitas', 'Anggota 2', 'CPU', [
        'Muat fitur & fold',
        'Metadata → + visual → + teks → + cross-modal (model tetap LightGBM)',
        'Tambahan: tanpa riwayat user, tanpa geo',
        'Feature importance (gain + SHAP)',
        'Tabel hasil vs ablasi paper',
    ]),
    ('05_imbalance', 'Skenario 1: Handling Imbalance', 'Anggota 3', 'CPU', [
        'Muat fitur & fold',
        'Baseline tanpa perlakuan (LightGBM)',
        'SMOGN (di fitur PCA / subsampel)',
        'Binned oversampling skor ekstrem',
        'LDS (label distribution smoothing) sebagai sample weight',
        'Analisis MAE ekstrem vs MAE/SRC keseluruhan',
    ]),
    ('06_model_comparison', 'Skenario 2: Perbandingan Model', 'Anggota 4', 'GPU', [
        'Muat fitur & fold',
        'CatBoost, LightGBM, XGBoost (Huber loss, tuning Optuna di fold 0)',
        'TabNet, MLP co-attention, FT-Transformer',
        'Simpan OOF + prediksi test tiap model ke `preds/`',
        'Tabel SRC/MAE (CV + test, CI bootstrap), waktu latih, plot prediksi vs aktual',
    ]),
    ('07_ensemble_analysis', 'Skenario 3: Ensemble + Analisis Hasil', 'Anggota 5', 'CPU', [
        'Muat OOF + prediksi test dari Skenario 2',
        'Single terbaik / simple average / weighted average',
        'Stacking 2-level (Ridge / ElasticNet / LightGBM)',
        'Context-aware stacking (OOF + kategori + statistik user)',
        'Analisis error: per kategori, rentang label, user lama vs baru, per bulan',
        'Ringkasan semua skenario + perbandingan dengan paper; simpan model final untuk Streamlit',
    ]),
]

out_dir = Path(sys.argv[1]) / 'notebooks'
for name, title, owner, runtime, sections in NOTEBOOKS:
    cells = [nbf.v4.new_markdown_cell(
        f'# {name[:2]} — {title}\n\n'
        f'**Penanggung jawab:** {owner} · **Runtime Colab:** {runtime}\n\n'
        '> **DRAF**: baru berisi sel konfigurasi dan kerangka. Isi lengkap menyusul.\n\n'
        '**Colab, sekali saja per notebook:** panel 📁 Files → klik *Mount Drive* → izinkan. '
        'Setelah itu Drive otomatis terhubung setiap notebook ini dibuka (selama notebook tidak di-share).'),
        nbf.v4.new_markdown_cell('## 0. Konfigurasi'),
        nbf.v4.new_code_cell(CONFIG.strip())]
    if runtime == 'GPU':
        cells.append(nbf.v4.new_code_cell(GPU_CHECK.strip()))
    for i, s in enumerate(sections, 1):
        cells.append(nbf.v4.new_markdown_cell(f'## {i}. {s}\n\n*(belum diisi)*'))
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
        'language_info': {'name': 'python'},
        'colab': {'provenance': []},
        **({'accelerator': 'GPU'} if runtime == 'GPU' else {})})
    nbf.write(nb, out_dir / f'{name}.ipynb')
    print('wrote', name)
