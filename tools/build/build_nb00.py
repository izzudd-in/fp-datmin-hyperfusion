"""Builds notebooks/00_download_sampling.ipynb (run: python build_nb00.py <repo_root>)."""
import sys
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 00 — Download & Sampling Dataset

**Tujuan:** mengambil **50.000 postingan** berlabel dari split *train* dataset
[`smpchallenge/SMP-Image`](https://huggingface.co/datasets/smpchallenge/SMP-Image) (305.613 postingan),
lalu menyimpan metadata + foto yang sudah di-resize. Notebook ini cukup **dijalankan sekali**;
semua notebook lain memakai hasilnya.

**Skema sampling (temporal + sistematis):**
1. Urutkan seluruh 305.613 postingan berdasarkan `Postdate` (waktu posting).
2. Ambil 50.000 baris dengan jarak sama (±setiap baris ke-6) → sampel menyebar rata sepanjang waktu
   dan distribusinya mirip data penuh.
3. **40.000 terlama = `train`** (nanti 5-fold CV di dalamnya), **10.000 terbaru = `test`** (holdout temporal).

**Metadata seluruh 305 ribu postingan** (`Pid`, `Uid`, `Postdate`, `label`, `Title`, `Alltags`) dibaca dulu untuk
sampling, lalu disimpan sebagai `raw_meta/full_meta.parquet` (dipakai notebook 02 untuk riwayat user). Sumbernya:
- `raw_meta/train_allmetadata_json.zip` (metadata resmi SMP Challenge, 71 MB) **kalau ada di Drive**: cepat. Isinya
  **identik** dengan parquet HF (urutan baris, `Pid`, label, `Postdate` sudah dicek sama persis).
- kalau tidak ada: semua 49 shard parquet (±26 GB) di-download dulu ke disk Colab, lalu kolom metadatanya dibaca.
  Di Colab ini hanya ±10–20 menit tambahan, jadi file JSON **tidak wajib**.

**Output** (di `data/sample_50k/`, tidak di-commit):

| File | Isi |
|---|---|
| `../raw_meta/full_meta.parquet` | metadata ringkas seluruh 305.613 postingan train (untuk riwayat user di notebook 02) |
| `sample_index.csv` | daftar `Pid` terpilih + `t_rank` (urutan waktu) + `split` |
| `metadata.parquet` | 25 kolom metadata asli (masih string, parsing di notebook 02) + info ukuran gambar asli + `split` |
| `images/{Pid}.jpg` | foto; foto asli SMP sudah kecil (sisi terpanjang ≤500 px) sehingga disimpan **byte aslinya**. Hanya yang >512 px / bukan RGB JPEG yang dikonversi (JPEG q=90, kolom `img_reencoded`) |
| `images.zip` | folder `images/` dalam satu file → untuk upload ke Google Drive |

**Cara menjalankan:** Google Colab (disarankan) atau lokal (Jupyter/VS Code, dari folder `notebooks/`).
Butuh login HuggingFace: Colab lewat Secret `HF_TOKEN`; lokal `hf auth login` di terminal.
""")

md(r"""
### Menjalankan di Google Colab

1. **Runtime → Change runtime type → CPU** sudah cukup (tidak perlu GPU; yang berat hanya download). ±1–1,5 jam.
2. Akun HuggingFace harus sudah menyetujui lisensi dataset `smpchallenge/SMP-Image` (isi formulir di halaman dataset).
   Panel 🔑 **Secrets** → tambah `HF_TOKEN` (token *Read*) → aktifkan *Notebook access*.
3. *(Opsional, hasil sama persis)* kalau ada, upload `train_allmetadata_json.zip` ke
   `MyDrive/SEM7/fp-datmin-50k/data/raw_meta/train_allmetadata_json.zip`. Subfolder `data/` dibuat otomatis.
4. **Runtime → Run all.** Izinkan akses Google Drive saat diminta.
5. Hasil tersimpan langsung di `MyDrive/SEM7/fp-datmin-50k/data/`. Kalau runtime terputus, *Run all* lagi: shard yang fotonya
   sudah lengkap dilewati.
""")

md("## 1. Konfigurasi")
code(r"""
import os, sys, io, json, time, zipfile, shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from tqdm.auto import tqdm

# ---------------- Pengaturan ----------------
N_SAMPLE     = 50_000    # mode uji coba: 5_000
TRAIN_FRAC   = 0.8       # 40k train (terlama) / 10k test (terbaru)
IMG_MAX_SIDE = 512       # sisi terpanjang foto setelah resize (px)
JPEG_QUALITY = 90
SHARDS       = None      # None = semua shard; mis. [0] untuk uji cepat 1 shard
KEEP_RAW     = False     # True = shard parquet tidak dihapus setelah diproses
REPO_ID      = 'smpchallenge/SMP-Image'
DRIVE_ROOT   = '/content/drive/MyDrive/SEM7/fp-datmin-50k'   # folder Drive tempat semua data & hasil
# --------------------------------------------

IN_COLAB = 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ
if IN_COLAB:
    from google.colab import drive, userdata
    drive.mount('/content/drive')
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
    DATA_DIR = Path(DRIVE_ROOT) / 'data'
    RAW_DIR  = Path('/content/hf_raw')                        # shard mentah: disk lokal Colab, bukan Drive
    IMG_DIR  = Path(f'/content/sample_{N_SAMPLE // 1000}k/images')  # ribuan file kecil lambat ditulis ke Drive → zip di akhir
else:
    ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
    DATA_DIR = ROOT / 'data'
    RAW_DIR  = DATA_DIR / 'hf'

SAMPLE_DIR = DATA_DIR / f'sample_{N_SAMPLE // 1000}k'
if not IN_COLAB:
    IMG_DIR = SAMPLE_DIR / 'images'
PART_DIR = SAMPLE_DIR / '_parts'          # hasil per shard → bisa dilanjutkan kalau terputus
JSON_ZIP = DATA_DIR / 'raw_meta' / 'train_allmetadata_json.zip'
FULL_META = DATA_DIR / 'raw_meta' / 'full_meta.parquet'

for d in (RAW_DIR, SAMPLE_DIR, IMG_DIR, PART_DIR, FULL_META.parent):
    d.mkdir(parents=True, exist_ok=True)

from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
print('HF login OK:', bool(api.whoami().get('name')))
print('DATA_DIR  :', DATA_DIR.resolve())
print('JSON meta :', 'ada' if JSON_ZIP.exists() else 'TIDAK ADA (pakai parquet)')
""")

md("""
## 2. Daftar shard train di HuggingFace
""")
code(r"""
info = api.dataset_info(REPO_ID, files_metadata=True)
train_files = sorted((s.rfilename, s.size) for s in info.siblings if s.rfilename.startswith('data/train-'))
print(f'{len(train_files)} shard train, total {sum(sz for _, sz in train_files) / 1e9:.2f} GB')
""")

md("""
## 3. Metadata seluruh data train (untuk sampling)

Kolom `Pid`, `Uid`, `Postdate`, `label` (untuk sampling) + `Title`, `Alltags` (untuk riwayat user di notebook 02).
`row` = posisi baris asli (urutan JSON = urutan parquet HF), dipakai sebagai pemecah seri kalau `Postdate` sama.
""")
code(r"""
META_COLS = ['Pid', 'Uid', 'Postdate', 'label', 'Title', 'Alltags']

def load_meta_from_json(path):
    z = zipfile.ZipFile(path)
    base = 'train_allmetadata_json/'
    ts = pd.DataFrame(json.load(z.open(base + 'train_temporalspatial_information.json')))
    lab = pd.read_csv(z.open(base + 'train_label.txt'), header=None, names=['label'])
    tx = pd.DataFrame(json.load(z.open(base + 'train_text.json')))[['Pid', 'Title', 'Alltags']]
    assert len(ts) == len(lab)
    meta = pd.DataFrame({'Pid': ts['Pid'].astype(str), 'Uid': ts['Uid'], 'Postdate': ts['Postdate'], 'label': lab['label']})
    return meta.merge(tx.assign(Pid=tx['Pid'].astype(str)), on='Pid', how='left', validate='1:1')   # urutan JSON tetap

def load_meta_from_parquet():
    # Tanpa JSON: download semua shard dulu (disk Colab cukup untuk ±26 GB); shard dipakai lagi di bagian 5.
    parts = []
    for fname, _ in tqdm(train_files, desc='baca metadata parquet'):
        local = hf_hub_download(REPO_ID, fname, repo_type='dataset', local_dir=RAW_DIR)
        parts.append(pq.read_table(local, columns=META_COLS).to_pandas())
    return pd.concat(parts, ignore_index=True)

if FULL_META.exists():
    full = pd.read_parquet(FULL_META)
else:
    full = load_meta_from_json(JSON_ZIP) if JSON_ZIP.exists() else load_meta_from_parquet()
    full['Pid'] = full['Pid'].astype(str)
    full['Postdate'] = pd.to_numeric(full['Postdate'])
    full['label'] = full['label'].astype('float64')
    full.to_parquet(FULL_META, index=False)
full['row'] = np.arange(len(full))

print('sumber           :', 'JSON zip' if JSON_ZIP.exists() else 'parquet HF', '→', FULL_META)
print('jumlah postingan :', len(full))
print('Pid duplikat     :', full['Pid'].duplicated().sum())
print('rentang waktu    :', pd.to_datetime(full['Postdate'].min(), unit='s'), '→',
      pd.to_datetime(full['Postdate'].max(), unit='s'))
print('label mean / std :', round(full['label'].mean(), 3), '/', round(full['label'].std(), 3))
""")

md("""
## 4. Sampling sistematis berdasarkan waktu + split temporal
""")
code(r"""
srt = full.sort_values(['Postdate', 'row'], kind='stable').reset_index(drop=True)
pick = np.linspace(0, len(srt) - 1, N_SAMPLE).round().astype(int)    # jarak ±len/N_SAMPLE (≈6)
assert len(np.unique(pick)) == N_SAMPLE

sample = srt.iloc[pick].reset_index(drop=True)
sample['t_rank'] = np.arange(N_SAMPLE)                               # 0 = paling lama
n_train = int(round(TRAIN_FRAC * N_SAMPLE))
sample['split'] = np.where(sample['t_rank'] < n_train, 'train', 'test')
sample[['Pid', 'Uid', 'Postdate', 'label', 't_rank', 'split', 'row']].to_csv(SAMPLE_DIR / 'sample_index.csv', index=False)

summ = sample.groupby('split').agg(
    n=('Pid', 'size'),
    mulai=('Postdate', lambda s: pd.to_datetime(s.min(), unit='s').date()),
    akhir=('Postdate', lambda s: pd.to_datetime(s.max(), unit='s').date()),
    label_mean=('label', 'mean'), label_std=('label', 'std'))
display(summ.loc[['train', 'test']].round(3))

vc = sample['Uid'].value_counts()
tr, te = sample[sample.split == 'train'], sample[sample.split == 'test']
print(f'user unik: {len(vc)} | user dengan ≥2 postingan: {(vc >= 2).sum()} '
      f'| postingan test yang user-nya ada di train: {te.Uid.isin(tr.Uid).mean():.1%}')
""")

md("""
## 5. Download per shard → ambil baris terpilih → resize foto → hapus shard

Tiap shard (±520 MB) di-download, baris terpilih diambil, foto di-resize lalu disimpan, kemudian shard **dihapus**
supaya disk tidak penuh. Hasil tiap shard disimpan di `_parts/`, jadi kalau proses terputus cukup jalankan ulang
sel ini: shard yang sudah selesai dilewati.

Info gambar asli (`orig_w`, `orig_h`, `orig_mode`, `orig_format`, `orig_bytes`) dicatat sebelum resize untuk EDA.
""")
code(r"""
WANTED = set(sample['Pid'])
META_SKIP = {'image'}

def save_image(pid, raw):
    out = IMG_DIR / f'{pid}.jpg'
    rec = {'Pid': pid, 'img_ok': False, 'img_reencoded': False, 'orig_w': np.nan, 'orig_h': np.nan,
           'orig_mode': None, 'orig_format': None, 'orig_bytes': len(raw) if raw else 0}
    if not raw:
        return rec
    try:
        im = Image.open(io.BytesIO(raw))
        rec.update(orig_w=im.width, orig_h=im.height, orig_mode=im.mode, orig_format=im.format)
        small = max(im.width, im.height) <= IMG_MAX_SIDE
        rec['img_reencoded'] = not (small and im.format == 'JPEG' and im.mode == 'RGB')
        if out.exists():
            pass
        elif not rec['img_reencoded']:
            out.write_bytes(raw)                 # sudah kecil & RGB JPEG: simpan byte asli (tanpa kompresi ulang)
        else:
            im = ImageOps.exif_transpose(im)
            if im.mode != 'RGB':
                im = im.convert('RGBA').convert('RGB') if 'A' in im.mode or im.mode == 'P' else im.convert('RGB')
            im.thumbnail((IMG_MAX_SIDE, IMG_MAX_SIDE), Image.LANCZOS)
            im.save(out, 'JPEG', quality=JPEG_QUALITY)
        rec['img_ok'] = True
    except Exception as e:
        print(f'  gambar rusak Pid={pid}: {e}')
    return rec

def download(fname, tries=3):
    for k in range(tries):
        try:
            return hf_hub_download(REPO_ID, fname, repo_type='dataset', local_dir=RAW_DIR)
        except Exception as e:
            print(f'  gagal download {fname} (percobaan {k + 1}): {e}')
            time.sleep(10)
    raise RuntimeError(f'download {fname} gagal')

def process_shard(fname):
    part = PART_DIR / (Path(fname).stem + '.parquet')
    if part.exists():
        done = pd.read_parquet(part, columns=['Pid', 'img_ok'])
        if all((IMG_DIR / f'{p}.jpg').exists() for p in done.loc[done.img_ok, 'Pid']):
            return 'skip'
        # mis. runtime Colab terputus: catatan shard ada di Drive, tapi foto di /content hilang → proses ulang
    local = download(fname)
    pf = pq.ParquetFile(local)
    meta_cols = [c for c in pf.schema_arrow.names if c not in META_SKIP]
    out = []
    for rg in range(pf.num_row_groups):
        pids = pf.read_row_group(rg, columns=['Pid']).column('Pid').to_pylist()
        keep = [i for i, p in enumerate(pids) if p in WANTED]
        if not keep:
            continue
        t = pf.read_row_group(rg).take(keep)
        meta = t.select(meta_cols).to_pandas()
        imgs = [save_image(pid, (im or {}).get('bytes'))
                for pid, im in zip(meta['Pid'], t.column('image').to_pylist())]
        out.append(meta.merge(pd.DataFrame(imgs), on='Pid'))
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=meta_cols)
    df['shard'] = Path(fname).stem
    df.to_parquet(part, index=False)
    del pf
    if not KEEP_RAW:
        os.remove(local)
    return len(df)

todo = train_files if SHARDS is None else [train_files[i] for i in SHARDS]
t0 = time.time()
for i, (fname, size) in enumerate(todo, 1):
    ts = time.time()
    res = process_shard(fname)
    print(f'[{i:2d}/{len(todo)}] {fname}  {size / 1e6:.0f} MB → {res} baris  '
          f'({time.time() - ts:.0f} s, total {(time.time() - t0) / 60:.1f} mnt)', flush=True)
""")

md("""
## 6. Gabungkan & validasi
""")
code(r"""
parts = sorted(PART_DIR.glob('*.parquet'))
meta = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
meta = meta.merge(sample[['Pid', 't_rank', 'split']], on='Pid', how='inner')
meta = meta.sort_values('t_rank').reset_index(drop=True)

print(f'shard selesai : {len(parts)}/{len(train_files)}')
print(f'baris terambil: {len(meta)}/{N_SAMPLE}  (Pid duplikat: {meta.Pid.duplicated().sum()})')
print(f'gambar OK     : {meta.img_ok.sum()}  | file jpg: {sum(1 for _ in IMG_DIR.glob("*.jpg"))}')
lab_diff = (meta.set_index('Pid')['label'] - sample.set_index('Pid')['label']).abs().max()
print(f'selisih label parquet vs JSON (maks): {lab_diff:.2e}')

complete = len(meta) == N_SAMPLE
if complete:
    meta.to_parquet(SAMPLE_DIR / 'metadata.parquet', index=False)
    print('→ tersimpan:', SAMPLE_DIR / 'metadata.parquet')
else:
    print('⚠ belum lengkap (mode uji / ada shard yang belum diproses): metadata.parquet belum ditulis')
""")

code(r"""
pd.set_option('display.max_columns', 40)
display(meta.head(3).T)
display(meta[['orig_w', 'orig_h', 'orig_bytes']].describe().round(0))
display(meta[['orig_format', 'orig_mode', 'img_reencoded']].value_counts(dropna=False).to_frame('jumlah'))
""")

md("""
## 7. Contoh foto (cek visual)
""")
code(r"""
import matplotlib.pyplot as plt
ok = meta[meta.img_ok]
ex = ok.sort_values('label').iloc[np.linspace(0, len(ok) - 1, 10).astype(int)]
fig, axes = plt.subplots(2, 5, figsize=(16, 7))
for ax, (_, r) in zip(axes.ravel(), ex.iterrows()):
    ax.imshow(Image.open(IMG_DIR / f'{r.Pid}.jpg'))
    ax.set_title(f'label {r.label:.2f}\n{r.Category}', fontsize=9)
    ax.axis('off')
plt.suptitle('Contoh foto dari skor terendah → tertinggi')
plt.tight_layout(); plt.show()
""")

md("""
## 8. Paket foto jadi satu zip (untuk Google Drive)

Ribuan file kecil sangat lambat dibaca dari Drive. Jadi foto disimpan sebagai **satu** `images.zip`
(tanpa kompresi ulang, karena JPEG sudah terkompresi). Notebook berikutnya di Colab cukup meng-unzip ke `/content`.
""")
code(r"""
if complete:
    zpath = SAMPLE_DIR / 'images.zip'
    with zipfile.ZipFile(zpath, 'w', compression=zipfile.ZIP_STORED) as z:
        for f in tqdm(sorted(IMG_DIR.glob('*.jpg')), desc='zip'):
            z.write(f, arcname=f'images/{f.name}')
    print(f'{zpath}  {zpath.stat().st_size / 1e9:.2f} GB')
else:
    print('lewati: sampel belum lengkap')
""")

md("""
## Langkah berikutnya

- **Colab:** file sudah langsung ada di Drive (`MyDrive/SEM7/fp-datmin-50k/data/`).
- **Lokal:** upload `data/raw_meta/full_meta.parquet` ke `MyDrive/SEM7/fp-datmin-50k/data/raw_meta/`, dan
  `data/sample_50k/metadata.parquet`, `sample_index.csv`, `images.zip` ke `MyDrive/SEM7/fp-datmin-50k/data/sample_50k/`.
- Lanjut ke `01_eda.ipynb` dan `02_preprocessing.ipynb` (keduanya hanya butuh hasil notebook ini).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'language_info': {'name': 'python'},
    'colab': {'provenance': []}})
out = Path(sys.argv[1]) / 'notebooks' / '00_download_sampling.ipynb'
nbf.write(nb, out)
print('wrote', out)
