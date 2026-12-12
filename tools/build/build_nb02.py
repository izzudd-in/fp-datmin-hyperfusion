"""Builds notebooks/02_preprocessing.ipynb (run: python build_nb02.py <repo_root>)."""
import sys
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 02 — Preprocessing + Skenario Variasi Preprocessing

**Penanggung jawab:** Anggota 1 · **Runtime Colab:** CPU (±15–20 menit) · **Butuh:** hasil notebook 00

*Runtime → Run all*, izinkan akses Google Drive.

Notebook ini mengubah metadata mentah (hampir semua string) menjadi **tabel fitur yang bersih dan bebas kebocoran
(leakage)**, membuat **fold CV** yang dipakai semua notebook berikutnya, lalu menjalankan **skenario variasi
preprocessing** (Anggota 1).

| Input | Output (di `data/features/`, kecuali disebut lain) |
|---|---|
| `sample_50k/metadata.parquet` | `base.parquet`: fitur tanpa label + teks bersih (untuk notebook 03) |
| `raw_meta/full_meta.parquet` (305 ribu postingan) | `folds.csv`: fold CV (5 blok waktu) |
| | `target_enc.parquet`: fitur berbasis label (riwayat user, kategori), versi per fold |
| | `preprocess_config.json`: daftar kolom & pengaturan terpilih |
| | `models/preprocess_full.pkl`: tabel encoding dari seluruh train (untuk Streamlit) |
| | `preds/lgbm_tabular_*`: prediksi baseline (pembanding notebook 04–07) |

**Keputusan desain (berdasarkan EDA notebook 01):**
1. **Fold = 5 blok waktu berurutan.** Di KFold acak, ±80% postingan validasi berasal dari user yang sudah dikenal
   (test: 40,5%), dan 91% grup unggahan beruntun terpecah antar fold. Dengan blok waktu: ±40% dan 5%.
2. **Fitur berbasis label dihitung *nested*.** Untuk model fold *k*, encoding baris latih dihitung dari blok latih
   *lain* (bukan dirinya sendiri), dan baris validasi/test dari semua blok latih. Dengan begitu fitur di data latih
   punya "kondisi" yang sama dengan validasi/test, dan **label validasi tidak pernah dipakai** untuk membuat fitur latih.
3. **Riwayat aktivitas user tanpa label** (jumlah postingan sebelumnya, jeda posting, unggahan beruntun) dihitung dari
   **metadata lengkap 305 ribu postingan**, tetapi **hanya dari postingan sebelumnya (kausal)**. Ini aman: tidak memakai
   label, dan informasi seperti ini memang tersedia di dunia nyata saat postingan baru dibuat.
4. **Riwayat popularitas user dari 305 ribu postingan** (`uh_*`). Sampel 50 ribu hanya mengambil setiap
   baris ke-6, sehingga riwayat tiap user jadi 6× lebih tipis. Label ±255 ribu postingan **di luar sampel** dipakai
   sebagai riwayat, dengan batas waktu = **awal blok waktu baris itu sendiri** (test: awal periode test). Tidak ada
   label sampel (latih/validasi/test) yang dipakai, dan tidak ada label dari periode test.
""")

md("## 0. Konfigurasi")
code(r"""
import os, sys, re, json, html, zipfile, pickle, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import lightgbm as lgb
from sklearn.model_selection import KFold
warnings.filterwarnings('ignore')

# ---------------- Pengaturan ----------------
N_SAMPLE   = 50_000
SEED       = 42
N_FOLDS    = 5
USER_M     = 1.0     # smoothing riwayat user (kecil: std label di dalam user hanya ±0,46)
CAT_M      = 20.0    # smoothing target encoding kategori (Concept banyak yang jarang)
IQR_K      = 1.5     # batas outlier label: [Q1 - k·IQR, Q3 + k·IQR]
MIN_YEAR   = 1990    # photo_firstdatetaken sebelum tahun ini dianggap placeholder
N_BOOT     = 1000    # resample bootstrap untuk interval kepercayaan 95%
DRIVE_ROOT = '/content/drive/MyDrive/SEM7/fp-datmin-50k'
# --------------------------------------------

IN_COLAB = 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    DATA_DIR = Path(DRIVE_ROOT) / 'data'
    assert DATA_DIR.exists(), f'{DATA_DIR} tidak ada: jalankan notebook 00 dulu'
else:
    ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
    DATA_DIR = ROOT / 'data'

SAMPLE_DIR = DATA_DIR / f'sample_{N_SAMPLE // 1000}k'
FEAT_DIR, MODEL_DIR, PRED_DIR = DATA_DIR / 'features', DATA_DIR / 'models', DATA_DIR / 'preds'
FIG_DIR = DATA_DIR / 'reports' / 'figures' / '02_preprocessing'
for d in (FEAT_DIR, MODEL_DIR, PRED_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)
FULL_META = DATA_DIR / 'raw_meta' / 'full_meta.parquet'      # dari notebook 00

sns.set_theme(style='whitegrid')
plt.rcParams.update({'figure.dpi': 100, 'axes.titleweight': 'bold'})
def savefig(name):
    plt.savefig(FIG_DIR / f'{name}.png', dpi=150, bbox_inches='tight')

raw = pd.read_parquet(SAMPLE_DIR / 'metadata.parquet')
print('metadata:', raw.shape, '| metadata 305k:', FULL_META.exists(), '| lightgbm', lgb.__version__)
""")

# ---------------- 1 ----------------
md(r"""
## 1. Parsing tipe & penyeragaman nilai kosong

Nilai kosong di data mentah ditulis dengan 4 cara (`""`, `"0"`, `None`, string `"None"`). Semua diseragamkan jadi
`NaN`, dan untuk kolom yang kosongnya bermakna dibuat **flag** `has_*` (karena "tidak mengisi deskripsi" itu sendiri
informatif: mean label 5,90 vs 6,82).

Kolom yang **dibuang**: `Mediastatus` (konstan), `Ispublic` (hanya 4 baris bernilai 0), `photo_firstdate` (99% kosong),
`img_filepath` (ID), `timezone_id` (sudah terwakili `timezone_offset`), `Pathalias` (hanya dipakai sebagai flag).
""")
code(r"""
df = pd.DataFrame({'Pid': raw['Pid'], 'Uid': raw['Uid'], 'split': raw['split'], 't_rank': raw['t_rank'],
                   'label': raw['label'].astype('float64')})
df['post_ts'] = raw['Postdate'].astype('int64')
df['post_dt'] = pd.to_datetime(df['post_ts'], unit='s')

# Lokasi: "" / "0" = tidak ada geotag (bukan koordinat 0,0)
lat = pd.to_numeric(raw['Latitude'], errors='coerce')
lon = pd.to_numeric(raw['Longitude'].replace('', np.nan), errors='coerce')
df['has_geo'] = (lon.notna() & (lat != 0)).astype(int)
df['lat'] = lat.where(df.has_geo == 1)
df['lon'] = lon.where(df.has_geo == 1)
df['geoacc'] = pd.to_numeric(raw['Geoaccuracy'], errors='coerce').where(df.has_geo == 1)

# Kategori (hierarki ketat Concept → Subcategory → Category)
for c in ['Category', 'Subcategory', 'Concept']:
    df[c] = raw[c].astype(str)

# Profil user (snapshot, konstan per user)
df['photo_count'] = raw['photo_count'].astype('float64')
df['ispro'] = raw['ispro'].astype('float64')
df['is_video'] = (raw['Mediatype'] == 'video').astype(int)

def present(s):
    return (s.notna() & (s.astype(str).str.strip() != '') & (s.astype(str) != 'None')).astype(int)
df['has_user_desc'] = present(raw['user_description'])
df['has_loc_desc'] = present(raw['location_description'])
df['has_pathalias'] = present(raw['Pathalias'])
df['has_timezone'] = present(raw['timezone_offset'])

# timezone_offset '+HH:MM' → jam (float)
off = raw['timezone_offset'].where(df.has_timezone == 1)
sign = np.where(off.str[0] == '-', -1, 1)
df['tz_offset_h'] = sign * (pd.to_numeric(off.str[1:3], errors='coerce') + pd.to_numeric(off.str[4:6], errors='coerce') / 60)

# Gambar (dari notebook 00)
df['orig_w'], df['orig_h'] = raw['orig_w'], raw['orig_h']
df['is_gray'] = (raw['orig_mode'] == 'L').astype(int)
df['log_bytes'] = np.log10(raw['orig_bytes'])
df['aspect_log2'] = np.log2(raw['orig_w'] / raw['orig_h'])

print(df.shape)
display(df[['has_geo', 'has_user_desc', 'has_loc_desc', 'has_pathalias', 'has_timezone', 'is_video', 'is_gray']].mean().round(3).to_frame('proporsi').T)
""")

md(r"""
### 1.1 Validitas `photo_firstdatetaken` → umur akun

Tanggal dianggap **tidak valid** jika: tidak bisa di-parse, sebelum tahun 1990 (placeholder 1800/1900), berupa tanggal
default kamera `2000-01-01 00:00:0x`, atau **setelah** tanggal posting. Umur akun = hari antara foto pertama user dan
waktu posting (`log1p`).
""")
code(r"""
ftxt = raw['photo_firstdatetaken'].fillna('')
ft = pd.to_datetime(raw['photo_firstdatetaken'], errors='coerce')
reasons = pd.DataFrame({
    'tidak bisa di-parse': ft.isna(),
    f'tahun < {MIN_YEAR}': ft.dt.year < MIN_YEAR,
    'default 2000-01-01 00:00:0x': ftxt.str.startswith('2000-01-01 00:00:0'),
    'setelah tanggal posting': ft > df['post_dt'],
})
valid = ~reasons.any(axis=1)
df['first_taken_valid'] = valid.astype(int)
df['acct_age_log'] = np.log1p((df['post_dt'] - ft).dt.days.where(valid))
display(reasons.mean().to_frame('proporsi').T.style.format('{:.1%}'))
print(f'umur akun valid: {valid.mean():.1%}')
""")

# ---------------- 2 ----------------
md(r"""
## 2. Pembersihan teks

Langkah: decode HTML entity (`&amp;` → `&`), hapus tag HTML dan URL, hapus garis dekorasi (`*****`), rapikan spasi,
huruf kecil. Judul berupa **nama file kamera** (`IMG_1234`, `DSC_0001`, ...) tidak punya makna semantik → diberi flag
`camera_title` dan tidak dipakai sebagai teks untuk CLIP. Tag diduplikasi-hapus dengan urutan tetap.

Kolom `text_clip` = `judul bersih. tag1 tag2 ...` menjadi input teks CLIP di notebook 03 (judul di depan karena
CLIP memotong di 77 token, ±8% postingan melebihinya).
""")
code(r"""
URL_RE = re.compile(r'(https?://\S+|www\.\S+|\b[\w-]+(\.[\w-]+)*\.(com|net|org|info|biz|co|io|me|de|fr|it|es|nl|uk|ru|jp|br|pl|be|ch|ca|au|tv)\b(/\S*)?)', re.I)
HTML_RE = re.compile(r'<[^>]+>')
DECOR_RE = re.compile(r'([*=\-_~#.|])\1{2,}')
CAMERA_RE = re.compile(r'^\s*(img|dsc|dscn|dscf|dcim|p\d{3}|_mg|sam|gopr|photo)[\s_-]*\d+', re.I)

def clean_text(s):
    if s is None or (isinstance(s, float) and np.isnan(s)) or s == 'None':
        return ''
    s = html.unescape(html.unescape(str(s)))
    s = HTML_RE.sub(' ', s)
    s = URL_RE.sub(' ', s)
    s = DECOR_RE.sub(' ', s)
    return re.sub(r'\s+', ' ', s).strip().lower()

def clean_tags(s):
    seen, out = set(), []
    for t in str(s or '').lower().split():
        if t not in seen:
            seen.add(t); out.append(t)
    return out

title_raw = raw['Title'].fillna('')
df['camera_title'] = title_raw.str.match(CAMERA_RE).astype(int)
df['title_has_url'] = title_raw.str.contains(r'https?://|www\.', case=False).astype(int)
df['title_clean'] = [clean_text(t) for t in title_raw]
tags = [clean_tags(t) for t in raw['Alltags']]
df['tags_clean'] = [' '.join(t) for t in tags]
df['user_desc_clean'] = [clean_text(t) for t in raw['user_description']]
df['loc_desc_clean'] = [clean_text(t) for t in raw['location_description']]

title_sem = df['title_clean'].where(df['camera_title'] == 0, '')
df['text_clip'] = [(f'{a}. {b}' if a else b).strip() for a, b in zip(title_sem, df['tags_clean'])]

df['n_tags'] = [len(t) for t in tags]
df['n_tags_raw'] = raw['Alltags'].fillna('').str.split().str.len()
df['title_words'] = df['title_clean'].str.split().str.len().fillna(0).astype(int)
df['title_chars'] = df['title_clean'].str.len()
df['has_title'] = (df['title_words'] > 0).astype(int)
df['user_desc_len'] = np.log1p(df['user_desc_clean'].str.len())

ex = raw.index[raw['user_description'].fillna('').str.contains('<a |&quot;|&amp;', case=False)][:2]
for i in ex:
    print('SEBELUM:', str(raw.loc[i, 'user_description'])[:160].replace('\n', ' '))
    print('SESUDAH:', df.loc[i, 'user_desc_clean'][:160], '\n')
display(df.loc[df.camera_title == 1, ['title_clean', 'text_clip']].head(3))
print(f"tag duplikat yang dibuang: {(df.n_tags_raw - df.n_tags).sum():,} | judul nama file kamera: {df.camera_title.mean():.1%}")
""")

# ---------------- 3 ----------------
md(r"""
## 3. Fitur tanpa label

### 3.1 Waktu
Jam & hari dalam bentuk siklik (sin/cos) supaya jam 23 dan jam 0 "berdekatan". Jam lokal memakai `timezone_offset`
bila ada. `days_since_start` disimpan untuk analisis, **tidak dipakai sebagai fitur model** (nilainya di test berada
di luar rentang train).
""")
code(r"""
dt = df['post_dt']
df['hour_utc'] = dt.dt.hour
df['dow'] = dt.dt.dayofweek
df['month'] = dt.dt.month
df['doy'] = dt.dt.dayofyear
df['is_weekend'] = (df['dow'] >= 5).astype(int)
df['hour_local'] = ((dt.dt.hour + dt.dt.minute / 60 + df['tz_offset_h']) % 24)
for c, period in [('hour_utc', 24), ('dow', 7), ('doy', 365.25)]:
    df[f'{c}_sin'] = np.sin(2 * np.pi * df[c] / period)
    df[f'{c}_cos'] = np.cos(2 * np.pi * df[c] / period)
df['days_since_start'] = (df['post_ts'] - df['post_ts'].min()) / 86400
df['log_photo_count'] = np.log10(df['photo_count'])
# koordinat 3D (lebih cocok untuk model neural daripada lat/lon mentah)
la, lo = np.radians(df['lat']), np.radians(df['lon'])
df['geo_x'], df['geo_y'], df['geo_z'] = np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)
""")

md(r"""
### 3.2 Riwayat aktivitas user (kausal, dari metadata lengkap 305 ribu postingan)

Untuk setiap postingan, hanya postingan user yang **lebih awal** yang dihitung:
`user_prev_posts` (jumlah postingan sebelumnya), `days_since_prev` (jeda dari postingan sebelumnya),
`user_posts_prev_24h` (aktivitas 24 jam terakhir: deteksi unggahan beruntun), dan `user_same_text_prev`
(berapa kali user sudah memposting judul + tag yang sama persis sebelumnya).
""")
code(r"""
full = pd.read_parquet(FULL_META)                          # Pid, Uid, Postdate, label, Title, Alltags
full['ts'] = full['Postdate'].astype('int64')
assert set(df.Pid) <= set(full.Pid)
_chk = df[['Pid', 'label']].merge(full[['Pid', 'label']], on='Pid', suffixes=('', '_full'))
assert np.allclose(_chk['label'], _chk['label_full']), 'label metadata 305k ≠ label sampel'

full = full.sort_values(['Uid', 'ts', 'Pid'], kind='stable').reset_index(drop=True)
ucode = full['Uid'].astype('category').cat.codes.astype('int64').values
key = ucode * 10**10 + full['ts'].values                  # urut per (user, waktu)
first = np.searchsorted(key, ucode * 10**10, 'left')     # indeks awal tiap user
before = np.searchsorted(key, key, 'left')               # postingan user yang benar-benar lebih awal
full['user_prev_posts'] = before - first
full['user_posts_prev_24h'] = before - np.searchsorted(key, key - 86400, 'left')
prev_ts = np.where(before > first, full['ts'].values[np.maximum(before - 1, 0)], np.nan)
full['days_since_prev'] = (full['ts'] - prev_ts) / 86400
txt = full['Title'].fillna('') + '|' + full['Alltags'].fillna('')
full['user_same_text_prev'] = full.assign(txt=txt).groupby(['Uid', 'txt'])['ts'].rank(method='min').astype(int) - 1

act = full[['Pid', 'user_prev_posts', 'user_posts_prev_24h', 'days_since_prev', 'user_same_text_prev']]
df = df.merge(act, on='Pid', how='left')
df['has_prev_post'] = (df['user_prev_posts'] > 0).astype(int)
df['user_prev_posts_log'] = np.log1p(df['user_prev_posts'])
df['days_since_prev_log'] = np.log1p(df['days_since_prev'])
tr0 = df[df.split == 'train']
display(tr0[['user_prev_posts', 'user_posts_prev_24h', 'days_since_prev', 'user_same_text_prev']].describe().round(2))
print('Spearman vs label (train):', {c: round(stats.spearmanr(tr0[c], tr0.label, nan_policy='omit')[0], 3)
      for c in ['user_prev_posts', 'user_posts_prev_24h', 'days_since_prev', 'user_same_text_prev']})
""")

md(r"""
### 3.3 Frekuensi kategori

Frekuensi `Subcategory`/`Concept` dihitung dari data **train** saja (tanpa label). `Category` & `Subcategory` juga
dipakai sebagai kategori native LightGBM; `Concept` (654 level) hanya lewat frekuensi + target encoding supaya tidak
overfit.
""")
code(r"""
trn_mask = df.split == 'train'
for c, name in [('Subcategory', 'sub_freq'), ('Concept', 'concept_freq')]:
    f = df.loc[trn_mask, c].value_counts()
    df[name] = df[c].map(f).fillna(0).astype(int)
CAT_LEVELS = {c: sorted(df.loc[trn_mask, c].unique()) for c in ['Category', 'Subcategory']}
for c in CAT_LEVELS:
    df[c + '_cat'] = pd.Categorical(df[c], categories=CAT_LEVELS[c])
print({c: len(v) for c, v in CAT_LEVELS.items()}, '| Concept test yang tidak ada di train:',
      f"{(df.loc[~trn_mask, 'concept_freq'] == 0).mean():.2%}")
""")

# ---------------- 4 ----------------
md(r"""
## 4. Fold CV: 5 blok waktu

Data train (40.000) diurutkan berdasarkan waktu lalu dibagi 5 blok berurutan @8.000 postingan. Test diberi fold `-1`.
""")
code(r"""
df = df.sort_values('t_rank').reset_index(drop=True)
is_tr = (df.split == 'train').values
df['fold'] = -1
df.loc[is_tr, 'fold'] = (np.arange(is_tr.sum()) * N_FOLDS // is_tr.sum())

tr = df[is_tr].copy()
te = df[~is_tr].copy()
rows = []
for k in range(N_FOLDS):
    v = tr[tr.fold == k]
    rows.append({'fold': k, 'n': len(v), 'mulai': v.post_dt.min().date(), 'akhir': v.post_dt.max().date(),
                 'mean label': v.label.mean(), 'user dikenal (dari fold lain)': v.Uid.isin(set(tr.Uid[tr.fold != k])).mean()})
rows.append({'fold': 'test', 'n': len(te), 'mulai': te.post_dt.min().date(), 'akhir': te.post_dt.max().date(),
             'mean label': te.label.mean(), 'user dikenal (dari fold lain)': te.Uid.isin(set(tr.Uid)).mean()})
display(pd.DataFrame(rows).set_index('fold').style.format({'mean label': '{:.3f}', 'user dikenal (dari fold lain)': '{:.1%}'}))
df[['Pid', 'split', 'fold', 't_rank']].to_csv(FEAT_DIR / 'folds.csv', index=False)
print('→ tersimpan:', FEAT_DIR / 'folds.csv')
""")

md(r"""
### 4.1 Riwayat popularitas user dari 305 ribu postingan (`uh_*`)

Sampel diambil setiap baris ke-6, jadi fitur `user_te_*` (bagian 5) hanya melihat ±1/6 riwayat tiap user. Padahal
`raw_meta/full_meta.parquet` (notebook 00) berisi label **seluruh** 305 ribu postingan. Bagian ini memakai label postingan
**di luar sampel** (±255 ribu) sebagai riwayat user.

**Aturan anti-kebocoran:** untuk setiap baris, hanya postingan luar-sampel milik user yang sama dengan waktu
**sebelum awal blok waktu baris itu sendiri** yang dihitung.

| Baris | Batas waktu riwayat |
|---|---|
| blok 0 (fold 0) | awal blok 0 → belum ada riwayat |
| blok *j* (fold *j*) | awal blok *j* |
| test | awal periode test (17 Jan 2016) |

Jadi label sampel (latih, validasi, maupun test) **tidak pernah** dipakai, dan baris validasi/test hanya melihat masa
lalu sebelum bloknya dimulai, persis seperti situasi nyata (label postingan terbaru belum diketahui). Karena fitur ini
hanya bergantung pada blok baris itu sendiri, nilainya sama untuk semua model fold.

| Fitur | Isi |
|---|---|
| `uh_count_log` | log(1 + jumlah postingan riwayat) |
| `uh_mean` | rata-rata label riwayat, di-*smoothing* ke rata-rata global (`USER_M`) |
| `uh_std` | simpangan baku label riwayat (≥ 2 postingan) |
| `uh_recent5`, `uh_last` | rata-rata 5 postingan terakhir, label postingan terakhir (popularitas user bisa bergeser) |
| `uh_gap_log` | log(1 + hari) sejak postingan riwayat terakhir (makin lama, makin kurang relevan) |
""")
code(r"""
UH_COLS = ['uh_count_log', 'uh_mean', 'uh_std', 'uh_recent5', 'uh_last', 'uh_gap_log']
T0 = int(df.loc[~is_tr, 'post_ts'].min())                  # awal periode test
blok_start = df[is_tr].groupby('fold')['post_ts'].min()
df['uh_cutoff'] = np.where(df['fold'] >= 0, df['fold'].map(blok_start), T0).astype('int64')
assert (df['uh_cutoff'] <= df['post_ts']).all()

ext = (full.loc[~full['Pid'].isin(set(df['Pid'])) & (full['ts'] < T0), ['Uid', 'ts', 'label']]
       .sort_values(['Uid', 'ts'], kind='stable').reset_index(drop=True))
uids = pd.Index(pd.unique(np.concatenate([ext['Uid'].values, df['Uid'].values])))
SH = 10**10                                                # kunci (user, waktu) dalam satu bilangan
ekey = uids.get_indexer(ext['Uid']).astype('int64') * SH + ext['ts'].values
rkey = uids.get_indexer(df['Uid']).astype('int64') * SH
lo = np.searchsorted(ekey, rkey, 'left')                   # postingan pertama user di ext
hi = np.searchsorted(ekey, rkey + df['uh_cutoff'].values, 'left')   # ... sampai sebelum batas waktu
y = ext['label'].values
c1, c2 = np.concatenate([[0], np.cumsum(y)]), np.concatenate([[0], np.cumsum(y ** 2)])
n = hi - lo
s1, s2 = c1[hi] - c1[lo], c2[hi] - c2[lo]
gm_ext = y.mean()
last = np.maximum(hi - 1, 0); r5 = np.maximum(lo, hi - 5)
df['uh_count_log'] = np.log1p(n)
df['uh_mean'] = (s1 + USER_M * gm_ext) / (n + USER_M)
df['uh_std'] = np.sqrt(np.clip(np.where(n > 1, (s2 - s1 ** 2 / np.maximum(n, 1)) / np.maximum(n - 1, 1), np.nan), 0, None))
df['uh_recent5'] = np.where(n > 0, (c1[hi] - c1[r5]) / np.maximum(hi - r5, 1), np.nan)
df['uh_last'] = np.where(n > 0, y[last], np.nan)
df['uh_gap_log'] = np.log1p(np.where(n > 0, (df['post_ts'].values - ext['ts'].values[last]) / 86400, np.nan))
tr, te = df[is_tr].copy(), df[~is_tr].copy()

print(f'postingan riwayat (di luar sampel, sebelum test): {len(ext):,} dari {len(full):,}')
blk = np.where(df['fold'] >= 0, 'fold ' + df['fold'].astype(str), 'test')
diag = pd.DataFrame({'blok': blk, 'punya_riwayat': n > 0, 'jumlah': n, 'label': df['label'], 'uh_mean': df['uh_mean']})
display(diag.groupby('blok').agg(n=('label', 'size'), punya_riwayat_305k=('punya_riwayat', 'mean'),
                                 median_jumlah=('jumlah', 'median'))
        .style.format({'punya_riwayat_305k': '{:.1%}'}))
h = diag['punya_riwayat']
print('Spearman uh_mean vs label (baris yang punya riwayat):',
      {b: round(stats.spearmanr(g['uh_mean'], g['label'])[0], 3) for b, g in diag[h].groupby(diag['blok'].eq('test').map({True: 'test', False: 'train'}))})
print(f"test: user dikenal dari 40k sampel = {te['Uid'].isin(set(tr['Uid'])).mean():.1%} | punya riwayat 305k = {(n[~is_tr] > 0).mean():.1%}")
""")

# ---------------- 5 ----------------
md(r"""
## 5. Fitur berbasis label (target encoding) — nested & fold-safe

**Fitur:**
- Riwayat popularitas user: `user_te_mean` (rata-rata label postingan user dengan smoothing ke rata-rata global),
  `user_te_count`, `user_te_std`, `user_te_min`, `user_te_max`. User yang belum pernah terlihat → rata-rata global, count 0.
- Kategori bertingkat: `cat_te` (smoothing ke rata-rata global) → `sub_te` (smoothing ke `cat_te`) → `concept_te`
  (smoothing ke `sub_te`), plus `concept_te_count`. Concept yang jarang otomatis "meminjam" nilai Subcategory-nya.

**Cara menghitung (contoh model fold 2):**

| Baris yang di-encode | Sumber label |
|---|---|
| latih, blok 0 | blok 1, 3, 4 |
| latih, blok 1 | blok 0, 3, 4 |
| latih, blok 3 / 4 | ... (selalu blok latih lain) |
| validasi (blok 2) | blok 0, 1, 3, 4 |
| test | blok 0, 1, 3, 4 |

Versi `full` (untuk model akhir & Streamlit): baris train di-encode dari 4 blok lainnya, test dari seluruh 40.000 train.
""")
code(r"""
TE_COLS = ['user_te_mean', 'user_te_count', 'user_te_std', 'user_te_min', 'user_te_max',
           'cat_te', 'sub_te', 'concept_te', 'concept_te_count']

def target_encode(ref, app):
    # Encode baris `app` memakai label dari `ref` (keduanya tidak boleh beririsan).
    gm = ref['label'].mean()
    out = pd.DataFrame(index=app.index)
    us = ref.groupby('Uid')['label'].agg(['sum', 'count', 'std', 'min', 'max'])
    n = app['Uid'].map(us['count']).fillna(0)
    out['user_te_mean'] = (app['Uid'].map(us['sum']).fillna(0) + USER_M * gm) / (n + USER_M)
    out['user_te_count'] = n
    out['user_te_std'] = app['Uid'].map(us['std'])
    out['user_te_min'] = app['Uid'].map(us['min'])
    out['user_te_max'] = app['Uid'].map(us['max'])

    def smooth(col, prior):
        st = ref.groupby(col)['label'].agg(['sum', 'count'])
        cnt = app[col].map(st['count']).fillna(0)
        return (app[col].map(st['sum']).fillna(0) + CAT_M * prior) / (cnt + CAT_M), cnt
    out['cat_te'], _ = smooth('Category', gm)
    out['sub_te'], _ = smooth('Subcategory', out['cat_te'])
    out['concept_te'], out['concept_te_count'] = smooth('Concept', out['sub_te'])
    return out

def encode_training_rows(rows, folds):
    # Baris latih: tiap blok di-encode dari blok latih lainnya.
    parts = [target_encode(rows[folds != j], rows[folds == j]) for j in np.unique(folds)]
    return pd.concat(parts).loc[rows.index]

# Encoding resmi untuk skema blok waktu → disimpan untuk notebook berikutnya
te_parts = []
for k in list(range(N_FOLDS)) + ['full']:
    trn = tr if k == 'full' else tr[tr.fold != k]
    blocks = [('train', encode_training_rows(trn, trn.fold.values), trn)]
    if k != 'full':
        blocks.append(('val', target_encode(trn, tr[tr.fold == k]), tr[tr.fold == k]))
    blocks.append(('test', target_encode(trn, te), te))
    for role, enc, src in blocks:
        enc = enc.copy(); enc.insert(0, 'Pid', src['Pid'].values); enc.insert(0, 'role', role); enc.insert(0, 'model', str(k))
        te_parts.append(enc)
TE_TABLE = pd.concat(te_parts, ignore_index=True)
TE_TABLE.to_parquet(FEAT_DIR / 'target_enc.parquet', index=False)
print('→ tersimpan:', FEAT_DIR / 'target_enc.parquet', TE_TABLE.shape)

chk = TE_TABLE.assign(user_dikenal=TE_TABLE.user_te_count > 0).pivot_table(index='model', columns='role', values='user_dikenal')
display(chk.style.format('{:.1%}', na_rep='–').set_caption('Proporsi baris dengan riwayat user (konsisten antar role = tidak ada pergeseran)'))
""")

# ---------------- 6 ----------------
md(r"""
## 6. Daftar fitur & fungsi evaluasi

Metrik: **SRC** (Spearman), **MAE**, serta MAE pada postingan dengan label asli ≤ P10 dan ≥ P90 train
(**MAE bawah / MAE atas**). Interval kepercayaan 95% dari bootstrap di test.
""")
code(r"""
NUM_COLS = ['hour_utc_sin', 'hour_utc_cos', 'dow_sin', 'dow_cos', 'doy_sin', 'doy_cos', 'month', 'is_weekend',
            'hour_local', 'tz_offset_h', 'has_timezone',
            'log_photo_count', 'ispro', 'acct_age_log', 'first_taken_valid',
            'has_user_desc', 'user_desc_len', 'has_loc_desc', 'has_pathalias',
            'user_prev_posts_log', 'has_prev_post', 'days_since_prev_log', 'user_posts_prev_24h', 'user_same_text_prev',
            'n_tags', 'title_words', 'title_chars', 'has_title', 'camera_title', 'title_has_url',
            'has_geo', 'lat', 'lon', 'geoacc', 'is_video',
            'orig_w', 'orig_h', 'aspect_log2', 'log_bytes', 'is_gray',
            'sub_freq', 'concept_freq'] + UH_COLS
CAT_COLS = ['Category_cat', 'Subcategory_cat']
FEATURES = NUM_COLS + CAT_COLS + TE_COLS
print(f'{len(FEATURES)} fitur: {len(NUM_COLS)} numerik, {len(CAT_COLS)} kategori native, {len(TE_COLS)} target encoding')

LOW_T, HIGH_T = tr.label.quantile(0.10), tr.label.quantile(0.90)

def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    lo, hi = y <= LOW_T, y >= HIGH_T
    return {'SRC': stats.spearmanr(y, p)[0], 'MAE': np.abs(y - p).mean(),
            'MAE bawah': np.abs(y - p)[lo].mean(), 'MAE atas': np.abs(y - p)[hi].mean()}

def bootstrap_ci(y, p, n=N_BOOT, seed=SEED):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n, len(y)))
    src = np.array([stats.spearmanr(y[i], p[i])[0] for i in idx])
    mae = np.abs(y[idx] - p[idx]).mean(axis=1)
    (s1, s2), (m1, m2) = np.percentile(src, [2.5, 97.5]), np.percentile(mae, [2.5, 97.5])
    return {'SRC 95% CI': f'[{s1:.4f}, {s2:.4f}]', 'MAE 95% CI': f'[{m1:.4f}, {m2:.4f}]'}
print(f'batas skor ekstrem: bawah ≤ {LOW_T:.2f}, atas ≥ {HIGH_T:.2f}')
""")

# ---------------- 7 ----------------
md(r"""
## 7. Skenario Anggota 1: variasi preprocessing

**Model tetap:** LightGBM, Huber loss (`alpha`=1,0), parameter sama untuk semua varian (tanpa tuning), early stopping
pada fold validasi. Fitur: tabular (metadata + teks dasar + riwayat user), **belum** memakai gambar/teks CLIP.
Prediksi test = rata-rata 5 model fold.

| Varian | Perlakuan pada label data latih |
|---|---|
| A0. Tanpa `uh_*` | seperti A, tetapi **tanpa** fitur riwayat user 305 ribu, untuk mengukur efeknya |
| A. Dibiarkan | tidak ada |
| B. Filter IQR | buang baris dengan label di luar `[Q1 − 1,5·IQR, Q3 + 1,5·IQR]` (seperti paper) |
| C. Capping IQR | label di luar batas tersebut **dipotong** ke batasnya (tidak dibuang) |

Batas IQR dihitung dari data latih tiap fold. Validasi dan test **tidak pernah** difilter atau dipotong.
""")
code(r"""
LGB_PARAMS = dict(objective='huber', alpha=1.0, metric='l1', learning_rate=0.03, num_leaves=63, min_child_samples=40,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  n_estimators=5000, random_state=SEED, deterministic=True, force_row_wise=True, verbose=-1)

def make_X(rows, enc, drop=()):
    X = rows[[c for c in NUM_COLS + CAT_COLS if c not in drop]].copy()
    X[TE_COLS] = enc[TE_COLS].values
    return X

def run_experiment(trn_all, tst, folds, variant='A', name=None, keep=False, drop=()):
    oof = np.full(len(trn_all), np.nan); tpred = np.zeros(len(tst)); fold_m, models = [], []
    for k in np.unique(folds):
        a, b = trn_all[folds != k], trn_all[folds == k]
        X_a = make_X(a, encode_training_rows(a, folds[folds != k]), drop)
        X_b, X_t = make_X(b, target_encode(a, b), drop), make_X(tst, target_encode(a, tst), drop)
        y_a = a['label'].values.copy()
        if variant in ('B', 'C'):
            q1, q3 = np.percentile(y_a, [25, 75]); lo, hi = q1 - IQR_K * (q3 - q1), q3 + IQR_K * (q3 - q1)
            if variant == 'B':
                keep_rows = (y_a >= lo) & (y_a <= hi); X_a, y_a = X_a[keep_rows], y_a[keep_rows]
            else:
                y_a = np.clip(y_a, lo, hi)
        m = lgb.LGBMRegressor(**LGB_PARAMS)
        m.fit(X_a, y_a, eval_set=[(X_b, b['label'].values)],
              callbacks=[lgb.early_stopping(200, first_metric_only=True, verbose=False)])
        oof[folds == k] = m.predict(X_b)
        tpred += m.predict(X_t) / len(np.unique(folds))
        fold_m.append(metrics(b['label'], oof[folds == k]))
        if keep: models.append(m)
    fm = pd.DataFrame(fold_m)
    res = {'name': name or variant, 'oof': oof, 'test_pred': tpred, 'models': models,
           'cv_mean': fm.mean().to_dict(), 'cv_std': fm.std().to_dict(), 'test': metrics(tst['label'], tpred),
           'best_iter': [m.best_iteration_ for m in models]}
    return res

FOLDS = tr['fold'].values
results = {}
for v in ['A0', 'A', 'B', 'C']:
    t0 = time.time()
    results[v] = run_experiment(tr, te, FOLDS, v, keep=(v == 'A'), drop=UH_COLS if v == 'A0' else ())
    print(f"varian {v}: CV SRC {results[v]['cv_mean']['SRC']:.4f} ± {results[v]['cv_std']['SRC']:.4f} | "
          f"test SRC {results[v]['test']['SRC']:.4f}, MAE {results[v]['test']['MAE']:.4f}  ({time.time() - t0:.0f} s)")
q1, q3 = tr.label.quantile([0.25, 0.75]); lo, hi = q1 - IQR_K * (q3 - q1), q3 + IQR_K * (q3 - q1)
print(f'\nbatas IQR (seluruh train): [{lo:.2f}, {hi:.2f}] → di luar batas: {((tr.label < lo) | (tr.label > hi)).mean():.2%} postingan '
      f'(semuanya di atas: label min = {tr.label.min():.1f})')
""")

md(r"""
### 7.1 Varian split: acak vs temporal

Pertanyaan: **seberapa jujur** estimasi performa kalau data dibagi acak?
- **D1. CV acak (KFold) di 40k train** → bandingkan skor CV-nya dengan skor test sebenarnya.
- **D2. Holdout acak**: 50.000 postingan diacak, 40.000 train / 10.000 test (mengabaikan waktu).

Varian D1/D2 memakai perlakuan outlier A, supaya yang berbeda hanya cara membagi data.
""")
code(r"""
rnd_folds = np.zeros(len(tr), int)
for k, (_, v) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(tr)):
    rnd_folds[v] = k
results['D1'] = run_experiment(tr, te, rnd_folds, 'A', name='D1')

allp = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
tr_r, te_r = allp.iloc[:len(tr)].copy(), allp.iloc[len(tr):].copy()
f_r = np.zeros(len(tr_r), int)
for k, (_, v) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(tr_r)):
    f_r[v] = k
results['D2'] = run_experiment(tr_r, te_r, f_r, 'A', name='D2')
print('test acak: postingan yang user-nya ada di train =', f'{te_r.Uid.isin(set(tr_r.Uid)).mean():.1%}', '(test temporal: 40,5%)')
""")

md("### 7.2 Hasil")
code(r"""
labels = {'A0': 'A0. Tanpa riwayat user 305k', 'A': 'A. Outlier dibiarkan', 'B': 'B. Filter IQR', 'C': 'C. Capping IQR',
          'D1': 'D1. CV acak (KFold), test temporal', 'D2': 'D2. Holdout acak (CV acak, test acak)'}
rows = []
for v, r in results.items():
    row = {'varian': labels[v], 'CV SRC': r['cv_mean']['SRC'], 'CV MAE': r['cv_mean']['MAE'],
           'test SRC': r['test']['SRC'], 'test MAE': r['test']['MAE'],
           'test MAE bawah': r['test']['MAE bawah'], 'test MAE atas': r['test']['MAE atas'],
           'selisih SRC (CV − test)': r['cv_mean']['SRC'] - r['test']['SRC']}
    if v in ('A0', 'A', 'B', 'C'):
        yt = te['label'].values
        row.update(bootstrap_ci(yt, r['test_pred']))
    rows.append(row)
summary = pd.DataFrame(rows).set_index('varian')
summary.to_csv(DATA_DIR / 'reports' / '02_scenario_preprocessing.csv')
display(summary.style.format({c: '{:.4f}' for c in summary.columns if 'CI' not in c}, na_rep='–')
        .highlight_max(subset=['CV SRC', 'test SRC'], color='#c6efce').highlight_min(subset=['CV MAE', 'test MAE'], color='#c6efce'))

# Efek riwayat user 305k: bootstrap berpasangan A vs A0 di test
yt = te['label'].values
idx = np.random.default_rng(SEED).integers(0, len(yt), (N_BOOT, len(yt)))
d = np.array([stats.spearmanr(yt[i], results['A']['test_pred'][i])[0] - stats.spearmanr(yt[i], results['A0']['test_pred'][i])[0] for i in idx])
print(f"riwayat user 305k (A − A0): ΔSRC test = {d.mean():+.4f}  CI 95% [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]")
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
s = summary.loc[[labels[v] for v in 'ABC']]
x = np.arange(len(s))
axes[0].bar(x - 0.2, s['CV SRC'], 0.4, label='CV (mean 5 fold)'); axes[0].bar(x + 0.2, s['test SRC'], 0.4, label='test')
axes[0].set_xticks(x, ['A', 'B', 'C']); axes[0].set_ylim(s[['CV SRC', 'test SRC']].min().min() - 0.02, s[['CV SRC', 'test SRC']].max().max() + 0.01)
axes[0].legend(); axes[0].set_title('7.2 SRC per varian outlier')
w = 0.25
for i, c in enumerate(['test MAE', 'test MAE bawah', 'test MAE atas']):
    axes[1].bar(x + (i - 1) * w, s[c], w, label=c.replace('test ', ''))
axes[1].set_xticks(x, ['A', 'B', 'C']); axes[1].legend(); axes[1].set_title('7.2 MAE test (keseluruhan & ekstrem)')
sp = summary.loc[[labels['A'], labels['D1'], labels['D2']]]
axes[2].barh(['A. blok waktu\n(CV → test temporal)', 'D1. KFold acak\n(CV → test temporal)', 'D2. semua acak\n(CV → test acak)'],
             sp['selisih SRC (CV − test)'], color=['tab:green', 'tab:orange', 'tab:red'])
axes[2].set_xlabel('CV SRC − test SRC  (positif = CV terlalu optimis)'); axes[2].set_title('7.2 Kejujuran estimasi CV')
plt.tight_layout(); savefig('scenario_preprocessing'); plt.show()
""")
code(r"""
# Analisis tambahan baseline (varian A): user lama vs user baru di test, dan feature importance
rA = results['A']
seen = te.Uid.isin(set(tr.Uid)).values
display(pd.DataFrame({'user lama (ada di train)': metrics(te.label[seen], rA['test_pred'][seen]),
                      'user baru': metrics(te.label[~seen], rA['test_pred'][~seen]),
                      'semua': rA['test']}).T.assign(n=[seen.sum(), (~seen).sum(), len(te)]).round(4))
imp = pd.DataFrame({f'f{k}': pd.Series(m.booster_.feature_importance('gain'), index=m.booster_.feature_name())
                    for k, m in enumerate(rA['models'])}).mean(axis=1)
imp = (imp / imp.sum()).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 7))
imp.head(25).sort_values().plot.barh(ax=ax, color='tab:blue'); ax.set_xlabel('proporsi gain (rata-rata 5 fold)')
ax.set_title('7.3 Feature importance baseline tabular (varian A)')
savefig('feature_importance_baseline'); plt.show()
print('iterasi terbaik per fold:', rA['best_iter'])
""")

md(r"""
### 7.3 Memilih varian default

Varian default untuk notebook 03–07 dipilih berdasarkan **CV SRC** (bukan test, supaya test tetap "tidak tersentuh").
Varian B/C hanya dipilih jika lebih baik dari A dengan selisih melebihi 1 standar deviasi antar fold; kalau tidak,
dipilih A (paling sederhana).
""")
code(r"""
best = 'A'
for v in ['B', 'C']:
    if results[v]['cv_mean']['SRC'] - results['A']['cv_mean']['SRC'] > results['A']['cv_std']['SRC']:
        best = v if results[v]['cv_mean']['SRC'] > results[best]['cv_mean']['SRC'] else best
print('varian outlier default:', labels[best])
""")

# ---------------- 8 ----------------
md("## 8. Simpan hasil")
code(r"""
TEXT_COLS = ['title_clean', 'tags_clean', 'text_clip', 'user_desc_clean', 'loc_desc_clean']
ID_COLS = ['Pid', 'Uid', 'split', 'fold', 't_rank', 'label', 'post_ts', 'Category', 'Subcategory', 'Concept']
EXTRA = ['days_since_start', 'hour_utc', 'dow', 'doy', 'photo_count', 'geo_x', 'geo_y', 'geo_z', 'days_since_prev', 'user_prev_posts',
         'uh_cutoff']
base = df[ID_COLS + [c for c in NUM_COLS if c not in ID_COLS] + CAT_COLS + EXTRA + TEXT_COLS]
base.to_parquet(FEAT_DIR / 'base.parquet', index=False)

config = {
    'n_sample': N_SAMPLE, 'n_folds': N_FOLDS, 'fold_scheme': '5 blok waktu berurutan (train diurutkan t_rank)',
    'seed': SEED, 'num_cols': NUM_COLS, 'cat_cols': CAT_COLS, 'te_cols': TE_COLS, 'text_cols': TEXT_COLS,
    'cat_levels': CAT_LEVELS, 'user_m': USER_M, 'cat_m': CAT_M, 'iqr_k': IQR_K, 'min_year': MIN_YEAR,
    'outlier_variant': best, 'low_thr': float(LOW_T), 'high_thr': float(HIGH_T),
    'lgb_params': {k: v for k, v in LGB_PARAMS.items()},
    'neural_note': 'model neural: imputasi + QuantileTransformer/StandardScaler di-fit pada fold latih (notebook 06)',
}
json.dump(config, open(FEAT_DIR / 'preprocess_config.json', 'w'), indent=2, default=str)

# Artefak inferensi (Streamlit): statistik dari SELURUH train
us = tr.groupby('Uid')['label'].agg(['sum', 'count', 'std', 'min', 'max'])
art = {'global_mean': tr.label.mean(), 'user_stats': us,
       'cat_stats': {c: tr.groupby(c)['label'].agg(['sum', 'count']) for c in ['Category', 'Subcategory', 'Concept']},
       'freq': {c: tr[c].value_counts() for c in ['Subcategory', 'Concept']}, 'config': config,
       # riwayat user 305k per user (batas waktu = awal periode test), untuk fitur uh_* postingan baru
       'uh_global_mean': gm_ext,
       'uh_user_stats': pd.DataFrame({'count': ext.groupby('Uid').size(), 'sum': ext.groupby('Uid')['label'].sum(),
                                      'std': ext.groupby('Uid')['label'].std(),
                                      'recent5': ext.groupby('Uid').tail(5).groupby('Uid')['label'].mean(),
                                      'last': ext.groupby('Uid')['label'].last(), 'last_ts': ext.groupby('Uid')['ts'].last()})}
pickle.dump(art, open(MODEL_DIR / 'preprocess_full.pkl', 'wb'))

# Prediksi baseline (pembanding untuk notebook berikutnya)
r = results[best]
pd.DataFrame({'Pid': tr.Pid, 'oof': r['oof']}).to_parquet(PRED_DIR / 'lgbm_tabular_oof.parquet', index=False)
pd.DataFrame({'Pid': te.Pid, 'pred': r['test_pred']}).to_parquet(PRED_DIR / 'lgbm_tabular_test.parquet', index=False)

for p in [FEAT_DIR / 'base.parquet', FEAT_DIR / 'folds.csv', FEAT_DIR / 'target_enc.parquet', FEAT_DIR / 'preprocess_config.json',
          MODEL_DIR / 'preprocess_full.pkl', PRED_DIR / 'lgbm_tabular_oof.parquet', PRED_DIR / 'lgbm_tabular_test.parquet']:
    print(f'{str(p):80s} {p.stat().st_size / 1e6:7.2f} MB')
print('base.parquet:', base.shape)
""")

md(r"""
### Cara memakai hasil ini di notebook berikutnya

```python
base = pd.read_parquet(FEAT_DIR / 'base.parquet')            # urut t_rank; kolom fold: 0–4 train, -1 test
te_tab = pd.read_parquet(FEAT_DIR / 'target_enc.parquet')     # kolom model ('0'..'4','full'), role ('train','val','test')
cfg = json.load(open(FEAT_DIR / 'preprocess_config.json'))
# model fold k: ambil te_tab[(model == str(k))] lalu gabungkan ke base lewat Pid sesuai role
```
""")

md(r"""
## 9. Ringkasan

**Preprocessing**
- 50.000 postingan → **59 fitur** model (48 numerik, 2 kategori native, 9 target encoding) + 5 kolom teks bersih.
- Umur akun valid untuk 87,4% postingan (sisanya placeholder / setelah tanggal posting → NaN).
- 11,6% judul adalah nama file kamera (tidak dipakai sebagai teks CLIP); 10.528 tag duplikat dibuang.
- Fitur aktivitas user kausal cukup informatif: postingan dalam 24 jam terakhir ρ = −0,22 (unggahan massal
  cenderung kurang populer per postingan), jeda sejak postingan sebelumnya ρ = +0,16.
- Fold 5 blok waktu: 34–48% postingan validasi punya riwayat user di sampel (test 40,5%); proporsi yang sama terjaga
  di baris latih berkat encoding nested.
- **Riwayat user 305 ribu (`uh_*`)**: 204.494 postingan di luar sampel (sebelum periode test) dipakai sebagai riwayat.
  Cakupan naik: 51,4% postingan test punya riwayat (dari sampel saja: 40,5%); blok 1–4 32–44%, blok 0 belum punya
  riwayat (memang tidak ada data sebelumnya). Rata-rata label riwayat berkorelasi kuat dengan label: ρ = 0,84 (train)
  dan 0,83 (test).

**Skenario variasi preprocessing (LightGBM, fitur tabular saja)**

| Varian | CV SRC | test SRC [CI 95%] | test MAE |
|---|---|---|---|
| A0. Tanpa `uh_*` | 0,702 ± 0,052 | 0,6705 [0,657; 0,683] | 1,372 |
| **A. Outlier dibiarkan** | **0,713 ± 0,057** | 0,7086 [0,696; 0,720] | **1,269** |
| B. Filter IQR | 0,711 ± 0,056 | 0,7096 [0,697; 0,721] | 1,272 |
| C. Capping IQR | 0,711 ± 0,058 | 0,7088 [0,696; 0,720] | 1,271 |
| D1. CV acak → test temporal | 0,896 | 0,7097 | 1,278 |
| D2. Semua acak | 0,887 | 0,8959 | 0,665 |

**Kesimpulan:**
1. **Riwayat user 305 ribu adalah perbaikan terbesar**: test SRC 0,6705 → 0,7086, **ΔSRC +0,038 (CI 95% bootstrap
   berpasangan [+0,034; +0,043])**, MAE 1,372 → 1,269, MAE atas 2,32 → 1,83. Sampel sistematis hanya memuat 1/6
   postingan tiap user; fitur ini mengembalikan riwayat yang hilang tanpa memakai label sampel atau label periode test.
2. **Perlakuan outlier tidak berpengaruh nyata** (selisih ≤ 0,001 SRC di test, CI saling tumpang tindih). Ini wajar: label
   hampir simetris dan batas IQR hanya mengenai 1,2% postingan (semuanya skor tinggi). Huber loss juga sudah tahan
   terhadap outlier. → default **A (dibiarkan)**, dipilih lewat CV. Filter IQR malah memperburuk MAE atas (1,91 vs 1,83)
   karena model tidak pernah melihat postingan yang sangat populer.
3. **Cara membagi data sangat berpengaruh.** CV acak memberi SRC 0,896, padahal performa sebenarnya di masa depan 0,710:
   **optimis 0,19**. CV blok waktu hanya optimis 0,005. Split acak penuh (D2) bahkan memberi test SRC 0,896 karena 81%
   postingan test berasal dari user yang sudah dikenal. Angka seperti ini tidak mencerminkan prediksi postingan baru.
4. Fitur terpenting: riwayat user (`user_te_mean`, `uh_recent5`, `user_te_min`), Subcategory, jumlah tag. Di test, user
   lama SRC 0,851 vs **user baru hanya 0,594** → informasi konten (gambar & teks, notebook 03) paling dibutuhkan untuk
   user baru.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'language_info': {'name': 'python'}, 'colab': {'provenance': []}})
out = Path(sys.argv[1]) / 'notebooks' / '02_preprocessing.ipynb'
nbf.write(nb, out)
print('wrote', out)
