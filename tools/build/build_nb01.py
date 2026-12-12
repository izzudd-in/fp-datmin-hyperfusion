"""Builds notebooks/01_eda.ipynb (run: python build_nb01.py <repo_root>)."""
import sys
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 01 — Exploratory Data Analysis (EDA)

**Penanggung jawab:** Anggota 1

**Data:** 50.000 postingan hasil notebook 00 (`data/sample_50k/`): **40.000 train** (28 Feb 2015 – 17 Jan 2016) dan
**10.000 test** (17 Jan – 29 Feb 2016, holdout temporal).

**Aturan:** semua statistik dan kesimpulan dihitung **hanya dari train**. Data test baru dipakai di bagian J
(perbandingan train vs test), supaya keputusan preprocessing/fitur tidak "mengintip" data uji.

**Isi:**

| Bagian | Topik | Pertanyaan yang dijawab |
|---|---|---|
| A | Struktur & kualitas data | kolom apa saja, bagaimana nilai kosong ditulis, ada duplikat / nilai tidak valid? |
| B | Label | bentuk distribusi, skor ekstrem, sifat diskret label |
| C | Kategori | apakah popularitas berbeda antar kategori/konsep? |
| D | Waktu | pola jam/hari, tren (drift) antar bulan |
| E | User | seberapa besar identitas user menentukan skor? → desain fold CV |
| F | Lokasi | cakupan geotag dan pengaruhnya |
| G | Teks | judul, tag, deskripsi user |
| H | Gambar | ukuran, rasio, statistik visual, contoh foto |
| I | Korelasi | fitur sederhana mana yang paling berhubungan dengan label |
| J | Train vs test | apakah distribusi bergeser? |
| K | Ringkasan | temuan → tindakan di preprocessing, fitur, dan model |

**Menjalankan di Colab:** runtime **CPU** cukup (±10–15 menit) · butuh hasil notebook 00 di `MyDrive/SEM7/fp-datmin-50k/data/`.
*Runtime → Run all*, izinkan akses Google Drive. Foto di-unzip dulu ke `/content` (±1–2 menit). Semua grafik juga
disimpan ke `data/reports/figures/01_eda/` untuk laporan.
""")

md("## 0. Konfigurasi & memuat data")
code(r"""
import os, sys, re, zipfile, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from PIL import Image
warnings.filterwarnings('ignore')

# ---------------- Pengaturan ----------------
N_SAMPLE    = 50_000
SEED        = 42
N_IMG_STATS = 10_000     # jumlah foto train untuk statistik visual (bagian H); None = semua
DRIVE_ROOT  = '/content/drive/MyDrive/SEM7/fp-datmin-50k'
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
FIG_DIR = DATA_DIR / 'reports' / 'figures' / '01_eda'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Foto: lokal sudah ada di folder images/; di Colab di-unzip dari Drive ke /content (jauh lebih cepat dibaca)
IMG_DIR = SAMPLE_DIR / 'images'
if IN_COLAB:
    IMG_DIR = Path(f'/content/sample_{N_SAMPLE // 1000}k/images')
    if not IMG_DIR.exists() or sum(1 for _ in IMG_DIR.glob('*.jpg')) < N_SAMPLE:
        print('unzip foto ke /content ...')
        with zipfile.ZipFile(SAMPLE_DIR / 'images.zip') as z:
            z.extractall(IMG_DIR.parent)
print('jumlah foto:', sum(1 for _ in IMG_DIR.glob('*.jpg')))

sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams.update({'figure.dpi': 100, 'axes.titleweight': 'bold'})
PAL = sns.color_palette('tab10')

def savefig(name):
    plt.savefig(FIG_DIR / f'{name}.png', dpi=150, bbox_inches='tight')

def rho(x, y):
    # Spearman rho, mengabaikan NaN
    ok = pd.notna(x) & pd.notna(y)
    return stats.spearmanr(np.asarray(x)[ok], np.asarray(y)[ok])[0]

raw = pd.read_parquet(SAMPLE_DIR / 'metadata.parquet')
print(raw.shape)
raw.head(3).T
""")

md(r"""
### Parsing ringan untuk EDA

Hampir semua kolom bertipe string. Di sini hanya diubah seperlunya untuk analisis (versi resmi ada di notebook 02):
angka, datetime, dan beberapa kolom turunan sederhana (jumlah tag, panjang judul, flag geo, dll.).
""")
code(r"""
df = raw.copy()
df['post_dt'] = pd.to_datetime(df['Postdate'].astype('int64'), unit='s')
df['lat'] = pd.to_numeric(df['Latitude'], errors='coerce')
df['lon'] = pd.to_numeric(df['Longitude'].replace('', np.nan), errors='coerce')
df['geoacc'] = pd.to_numeric(df['Geoaccuracy'], errors='coerce')
df['has_geo'] = df['lon'].notna() & (df['lat'] != 0)
df.loc[~df['has_geo'], ['lat', 'lon', 'geoacc']] = np.nan   # Geoaccuracy 0 = tidak ada geotag

df['first_taken'] = pd.to_datetime(df['photo_firstdatetaken'], errors='coerce')
df['n_tags'] = df['Alltags'].fillna('').str.split().str.len()
df['title_words'] = df['Title'].fillna('').str.split().str.len()
df['title_chars'] = df['Title'].fillna('').str.len()
df['has_title'] = df['title_words'] > 0
df['has_user_desc'] = df['user_description'].notna() & (df['user_description'].str.strip() != '')
df['has_loc_desc'] = df['location_description'].notna() & (df['location_description'].str.strip() != '')
df['has_pathalias'] = df['Pathalias'].notna() & (df['Pathalias'] != 'None')
df['has_timezone'] = df['timezone_offset'].notna()
df['aspect'] = df['orig_w'] / df['orig_h']
df['views_per_day'] = 2 ** df['label'] - 1

tr = df[df.split == 'train'].copy()
te = df[df.split == 'test'].copy()
print(f'train {len(tr):,} | test {len(te):,}')
""")

# ---------------- A ----------------
md("## A. Struktur & kualitas data")
md("### A1. Ringkasan kolom: tipe, jumlah nilai unik, dan cara nilai kosong ditulis")
code(r"""
orig_cols = [c for c in raw.columns if c not in ('img_ok', 'img_reencoded', 'orig_w', 'orig_h', 'orig_mode',
                                                   'orig_format', 'orig_bytes', 'shard', 't_rank', 'split')]
rows = []
for c in orig_cols:
    s = tr[c]
    is_str = s.dtype == object
    rows.append({
        'kolom': c, 'dtype': str(s.dtype), 'n_unik': s.nunique(),
        'NaN/None': s.isna().mean(),
        '"" (kosong)': (s == '').mean() if is_str else 0.0,
        '"None" (string)': (s == 'None').mean() if is_str else 0.0,
        '"0"': (s == '0').mean() if is_str else 0.0,
        'contoh': str(s.dropna().iloc[0])[:40] if s.notna().any() else None,
    })
colinfo = pd.DataFrame(rows).set_index('kolom')
pct = ['NaN/None', '"" (kosong)', '"None" (string)', '"0"']
colinfo.style.format({c: '{:.1%}' for c in pct}).background_gradient(subset=pct, cmap='Reds', vmin=0, vmax=1)
""")
md(r"""
**Catatan cara membaca:** `"0"` pada `Latitude`/`Geoaccuracy` dan `""` pada `Longitude` berarti **tidak ada geotag**
(bukan koordinat 0,0). `Pathalias` memakai string `"None"`. Kolom lain memakai `None` biasa.
Preprocessing harus menyeragamkan semua bentuk ini menjadi NaN + flag missing.
""")

code(r"""
miss = pd.Series({
    'Longitude/Latitude (geo)': 1 - tr['has_geo'].mean(),
    'photo_firstdate': tr['photo_firstdate'].isna().mean(),
    'location_description': 1 - tr['has_loc_desc'].mean(),
    'user_description': 1 - tr['has_user_desc'].mean(),
    'timezone_offset / timezone_id': 1 - tr['has_timezone'].mean(),
    'Pathalias': 1 - tr['has_pathalias'].mean(),
    'Title': 1 - tr['has_title'].mean(),
    'photo_firstdatetaken': tr['first_taken'].isna().mean(),
    'photo_count / ispro': tr['photo_count'].isna().mean(),
}).sort_values()
fig, ax = plt.subplots(figsize=(8, 4))
miss.plot.barh(ax=ax, color=PAL[3])
for i, v in enumerate(miss):
    ax.text(v + 0.01, i, f'{v:.1%}', va='center', fontsize=9)
ax.set_xlim(0, 1.12); ax.set_xlabel('proporsi kosong (train)'); ax.set_title('A1. Missing value per kolom (setelah diseragamkan)')
savefig('A1_missing'); plt.show()
""")

md("### A2. Kolom konstan / hampir konstan")
code(r"""
for c in ['Mediastatus', 'Ispublic', 'Mediatype', 'orig_format', 'orig_mode']:
    print(f'{c:12s}', tr[c].value_counts(dropna=False).to_dict())
print('\nmean label per Mediatype:', tr.groupby('Mediatype')['label'].agg(['size', 'mean']).round(2).to_dict('index'))
""")

md("### A3. Duplikat: `Pid`, foto identik, dan unggahan beruntun (judul + tag sama)")
code(r"""
print('Pid duplikat:', df['Pid'].duplicated().sum())

def md5(pid):
    return hashlib.md5((IMG_DIR / f'{pid}.jpg').read_bytes()).hexdigest()
df['img_md5'] = [md5(p) for p in df['Pid']]
dup = df[df['img_md5'].duplicated(keep=False)]
grp = dup.groupby('img_md5')
print(f'postingan dengan foto identik: {len(dup)} ({grp.ngroups} grup) | '
      f'grup lintas user: {(grp.Uid.nunique() > 1).sum()} | grup lintas train/test: {(grp.split.nunique() > 1).sum()}')
print('rata-rata selisih label di dalam grup foto identik:', round(grp['label'].agg(lambda s: s.max() - s.min()).mean(), 2))

same_text = tr.duplicated(['Uid', 'Title', 'Alltags'], keep=False)
print(f'\npostingan train yang judul+tag-nya sama dengan postingan lain milik user yang sama: {same_text.mean():.1%}')
g = tr[same_text].groupby(['Uid', 'Title', 'Alltags'])['label']
print('std label di dalam grup "unggahan beruntun" (median):', round(g.std().median(), 2), '| std label keseluruhan:', round(tr.label.std(), 2))
""")

md("### A4. Validitas tanggal `photo_firstdatetaken` (dipakai untuk umur akun)")
code(r"""
ft, pdt = tr['first_taken'], tr['post_dt']
print('tidak bisa di-parse :', ft.isna().sum())
print('tahun < 1990        :', f'{(ft.dt.year < 1990).mean():.1%}')
print('setelah tanggal post:', f'{(ft > pdt).mean():.1%}')
print('nilai paling sering :')
print(tr['photo_firstdatetaken'].value_counts().head(6).to_string())

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.hist(ft.dt.year.dropna(), bins=np.arange(1800, 2018), color=PAL[0])
ax.set_yscale('log'); ax.set_xlabel('tahun photo_firstdatetaken'); ax.set_ylabel('jumlah (log)')
ax.set_title('A4. Tahun foto pertama yang diambil user: ada nilai placeholder (1800, 1900, 2000-01-01)')
savefig('A4_firstdatetaken'); plt.show()
""")
md(r"""
**Implikasi:** tanggal sebelum ±1990, tanggal default kamera (`2000-01-01 00:00:0x`), dan tanggal setelah waktu
posting dianggap **tidak valid** → NaN + flag, sebelum menghitung umur akun.
""")

# ---------------- B ----------------
md("## B. Label (skor popularitas)")
md("### B1. Distribusi")
code(r"""
y = tr['label']
desc = pd.Series({'n': len(y), 'mean': y.mean(), 'std': y.std(), 'min': y.min(), 'max': y.max(),
                  'skewness': stats.skew(y), 'kurtosis (excess)': stats.kurtosis(y)}).round(3)
display(desc.to_frame('label (train)').T)

q = y.quantile([0.01, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99])
display(pd.DataFrame({'label': q.round(2), 'views/hari ≈': (2 ** q - 1).round(1)}).T)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.histplot(y, bins=80, kde=True, ax=axes[0], color=PAL[0])
for qq, c in [(0.10, PAL[3]), (0.90, PAL[2])]:
    axes[0].axvline(y.quantile(qq), ls='--', color=c, label=f'P{int(qq*100)} = {y.quantile(qq):.2f}')
axes[0].legend(); axes[0].set_title('B1. Histogram label')
stats.probplot(y, dist='norm', plot=axes[1]); axes[1].set_title('B1. QQ-plot vs normal')
sns.histplot(np.log10(tr['views_per_day'] + 1), bins=80, ax=axes[2], color=PAL[1])
axes[2].set_xlabel('log10(views/hari + 1)'); axes[2].set_title('B1. Skala views/hari (log10)')
plt.tight_layout(); savefig('B1_label_dist'); plt.show()
""")

md("### B2. Label bersifat diskret di skor rendah")
code(r"""
vc = y.round(2).value_counts()
top = vc.head(10)
display(pd.DataFrame({'label': top.index, 'jumlah': top.values, 'views/hari': (2 ** top.index - 1).round(2)}))
print(f'nilai unik label: {y.nunique()} | 10 nilai terbanyak mencakup {top.sum() / len(y):.1%} data')
print(f'proporsi label = 1.0 (≈1 view/hari, nilai minimum): {(y == 1).mean():.1%}')
low = y[y < 5]
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.hist(low, bins=400, color=PAL[0]); ax.set_xlabel('label (< 5)'); ax.set_ylabel('jumlah')
ax.set_title('B2. Di skor rendah label menumpuk di nilai-nilai tertentu')
savefig('B2_label_discrete'); plt.show()
""")
md(r"""
**Kenapa diskret:** label = `log2(views/hari + 1)` dan views/hari dihitung dari jumlah views (bilangan bulat) dibagi
umur postingan, jadi postingan dengan views sedikit hanya bisa punya beberapa nilai tertentu. Akibatnya banyak
nilai kembar (*ties*) di skor rendah: ini memengaruhi SRC dan membuat skor ekstrem bawah sulit dibedakan.
""")

# ---------------- C ----------------
md("## C. Kategori (`Category` → `Subcategory` → `Concept`)")
code(r"""
print('hierarki ketat? Subcategory→Category unik:', tr.groupby('Subcategory').Category.nunique().max() == 1,
      '| Concept→Subcategory unik:', tr.groupby('Concept').Subcategory.nunique().max() == 1)
print('jumlah level:', {c: tr[c].nunique() for c in ['Category', 'Subcategory', 'Concept']})

order = tr.groupby('Category')['label'].median().sort_values(ascending=False).index
fig, axes = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={'width_ratios': [1, 2]})
tr['Category'].value_counts().reindex(order).plot.barh(ax=axes[0], color=PAL[0])
axes[0].invert_yaxis(); axes[0].set_title('C1. Jumlah postingan per Category'); axes[0].set_xlabel('jumlah')
sns.boxplot(data=tr, y='Category', x='label', order=order, ax=axes[1], color=PAL[1], fliersize=1)
axes[1].set_title('C1. Label per Category (urut median)')
plt.tight_layout(); savefig('C1_category'); plt.show()

def kruskal_eps2(col):
    groups = [g['label'].values for _, g in tr.groupby(col)]
    H, p = stats.kruskal(*groups)
    eps2 = (H - len(groups) + 1) / (len(tr) - len(groups))   # effect size epsilon-squared
    return H, p, eps2
for c in ['Category', 'Subcategory', 'Concept']:
    H, p, e = kruskal_eps2(c)
    print(f'Kruskal-Wallis {c:12s}: H={H:9.1f}  p={p:.1e}  epsilon²={e:.3f}')
""")
code(r"""
cs = tr.groupby('Concept')['label'].agg(['size', 'mean'])
print(f'postingan per Concept: median {cs["size"].median():.0f}, min {cs["size"].min()}, max {cs["size"].max()} | '
      f'Concept dengan < 20 postingan: {(cs["size"] < 20).mean():.1%}')
big = cs[cs['size'] >= 30].sort_values('mean')
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
big.head(12)['mean'].plot.barh(ax=axes[0], color=PAL[3]); axes[0].set_title('C2. 12 Concept dengan rata-rata label terendah (n ≥ 30)')
big.tail(12)['mean'].plot.barh(ax=axes[1], color=PAL[2]); axes[1].set_title('C2. 12 Concept dengan rata-rata label tertinggi (n ≥ 30)')
for a in axes: a.set_xlabel('mean label')
plt.tight_layout(); savefig('C2_concept'); plt.show()
""")
md(r"""
**Implikasi:** `Concept` punya ratusan level dengan jumlah postingan sangat tidak merata → perlu **target encoding
dengan smoothing** (fold-safe) atau kategori native CatBoost, bukan one-hot. Karena hierarkinya ketat,
`Category`/`Subcategory` bisa dipakai sebagai "cadangan" untuk Concept yang jarang.
""")

# ---------------- D ----------------
md("## D. Waktu posting")
code(r"""
wk = df.set_index('post_dt').groupby('split').resample('W')['label'].agg(['size', 'mean']).reset_index()
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
for s, c in [('train', PAL[0]), ('test', PAL[3])]:
    w = wk[wk.split == s]
    axes[0].bar(w['post_dt'], w['size'], width=6, color=c, label=s)
    axes[1].plot(w['post_dt'], w['mean'], marker='o', ms=3, color=c, label=s)
axes[0].set_ylabel('postingan / minggu'); axes[0].legend(); axes[0].set_title('D1. Volume dan rata-rata label per minggu')
axes[1].axhline(tr.label.mean(), ls='--', color='gray', lw=1); axes[1].set_ylabel('mean label'); axes[1].legend()
plt.tight_layout(); savefig('D1_weekly'); plt.show()

mon = tr.groupby(tr.post_dt.dt.to_period('M'))['label'].agg(['size', 'mean', 'median']).round(2)
display(mon.T)
print('Spearman label vs waktu posting (train):', round(rho(tr['Postdate'].astype('int64'), tr['label']), 3))
""")
code(r"""
tr['hour_utc'] = tr.post_dt.dt.hour
tr['dow'] = tr.post_dt.dt.dayofweek
# jam lokal: hanya untuk postingan yang punya timezone_offset (format '+HH:MM' / '-HH:MM')
off = tr['timezone_offset'].dropna()
sign = np.where(off.str[0] == '-', -1, 1)
off_h = sign * (off.str[1:3].astype(int) + off.str[4:6].astype(int) / 60)
tr['hour_local'] = np.nan
tr.loc[off.index, 'hour_local'] = ((tr.loc[off.index, 'post_dt'].dt.hour + tr.loc[off.index, 'post_dt'].dt.minute / 60 + off_h) % 24).astype(int)

fig, axes = plt.subplots(1, 3, figsize=(17, 4))
for ax, col, lab in [(axes[0], 'hour_utc', 'jam (UTC)'), (axes[1], 'hour_local', 'jam lokal (tz user)')]:
    g = tr.groupby(col)['label'].agg(['size', 'mean'])
    ax2 = ax.twinx(); ax2.bar(g.index, g['size'], color=PAL[0], alpha=0.25); ax2.set_ylabel('jumlah'); ax2.grid(False)
    ax.plot(g.index, g['mean'], color=PAL[3], marker='o', ms=3); ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_xlabel(lab); ax.set_ylabel('mean label'); ax.set_title(f'D2. Label per {lab}')
hm = tr.pivot_table(index='dow', columns='hour_utc', values='label', aggfunc='mean')
hm.index = ['Sen', 'Sel', 'Rab', 'Kam', 'Jum', 'Sab', 'Min']
sns.heatmap(hm, cmap='RdBu_r', center=tr.label.mean(), ax=axes[2], cbar_kws={'label': 'mean label'})
axes[2].set_title('D2. Mean label: hari × jam (UTC)'); axes[2].set_xlabel('jam (UTC)')
plt.tight_layout(); savefig('D2_hour_dow'); plt.show()
print('Spearman: jam UTC', round(rho(tr.hour_utc, tr.label), 3), '| jam lokal', round(rho(tr.hour_local, tr.label), 3),
      '| hari', round(rho(tr.dow, tr.label), 3))
""")

# ---------------- E ----------------
md("## E. User")
md("### E1. Distribusi postingan per user (long tail)")
code(r"""
vc = tr['Uid'].value_counts()
print(f'user unik: {len(vc):,} | user dengan 1 postingan: {(vc == 1).mean():.1%} | '
      f'postingan dari user dengan ≥2 postingan: {vc[vc >= 2].sum() / len(tr):.1%}')
print(f'10% user teratas menyumbang {vc.head(int(len(vc) * 0.1)).sum() / len(tr):.1%} postingan | maks {vc.max()} postingan/user')
cnt = vc.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(cnt.index, cnt.values, 'o', ms=4, color=PAL[0])
ax.set_xlabel('jumlah postingan per user (log)'); ax.set_ylabel('jumlah user (log)'); ax.set_title('E1. Long tail postingan per user')
savefig('E1_posts_per_user'); plt.show()
""")
md("### E2. Seberapa besar identitas user menentukan skor?")
code(r"""
n_u = tr.groupby('Uid')['label'].transform('size')
s_u = tr.groupby('Uid')['label'].transform('sum')
multi = n_u >= 2
loo = (s_u - tr['label']) / (n_u - 1)          # rata-rata label postingan LAIN milik user yang sama (leave-one-out)
t = tr[multi]
within = t.groupby('Uid')['label'].var(ddof=0).mul(t.groupby('Uid').size()).sum()
total = ((t['label'] - t['label'].mean()) ** 2).sum()
print(f'(user ≥2 postingan, {multi.mean():.1%} data train)')
print(f'  proporsi variansi label yang dijelaskan identitas user (eta²): {1 - within / total:.3f}')
print(f'  std label di dalam user (median, user ≥5 postingan): {tr[n_u >= 5].groupby("Uid")["label"].std().median():.2f}  vs std keseluruhan {tr.label.std():.2f}')
print(f'  prediksi = rata-rata postingan lain user tsb → SRC {rho(loo[multi], tr.label[multi]):.3f}, MAE {(loo[multi] - tr.label[multi]).abs().mean():.3f}')

fig, ax = plt.subplots(figsize=(6, 5))
hb = ax.hexbin(loo[multi], tr.label[multi], gridsize=50, bins='log', cmap='viridis')
ax.plot([1, 16], [1, 16], 'r--', lw=1); ax.set_xlabel('rata-rata label postingan lain milik user'); ax.set_ylabel('label')
ax.set_title('E2. Riwayat user vs label'); plt.colorbar(hb, label='log(jumlah)')
savefig('E2_user_history'); plt.show()
""")
md(r"""
**Ini temuan terpenting EDA.** Postingan dari user yang sama skornya sangat mirip (std di dalam user jauh lebih kecil
dari std keseluruhan). Artinya fitur **riwayat user** akan menjadi fitur terkuat, sama seperti di paper (User ID = top-1).
Konsekuensinya ada dua:
1. Fitur ini **wajib dihitung fold-safe** (hanya dari fold latih), kalau tidak, skor validasi bocor dan terlalu bagus.
2. Model harus tetap bisa memprediksi **user baru** (±60% postingan test) dari konten (gambar, teks, kategori, waktu).
""")
md("### E3. Desain fold CV: seberapa mirip kondisi validasi dengan kondisi test?")
code(r"""
from sklearn.model_selection import KFold, GroupKFold
trs = tr.sort_values('t_rank').reset_index(drop=True)

def seen_rate(fold):
    return np.mean([trs.Uid[fold == k].isin(set(trs.Uid[fold != k])).mean() for k in range(5)])

schemes = {}
f = np.zeros(len(trs), int)
for k, (_, v) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(trs)): f[v] = k
schemes['KFold acak'] = f.copy()
for k, (_, v) in enumerate(GroupKFold(5).split(trs, groups=trs.Uid)): f[v] = k
schemes['GroupKFold per user'] = f.copy()
schemes['Blok waktu (5 blok berurutan)'] = (np.arange(len(trs)) * 5 // len(trs))

test_seen = te.Uid.isin(set(tr.Uid)).mean()
res = pd.DataFrame({'% postingan validasi yang user-nya ada di fold latih': {k: seen_rate(v) for k, v in schemes.items()}})
res.loc['>> kondisi test sebenarnya'] = test_seen
display(res.style.format('{:.1%}'))

# unggahan beruntun (user + judul + tag sama): berapa persen grup yang terpecah ke >1 fold?
key = trs['Uid'] + '|' + trs['Title'].fillna('') + '|' + trs['Alltags'].fillna('')
multi_key = key.duplicated(keep=False)
for name, fold in schemes.items():
    split_grp = pd.Series(fold[multi_key.values], index=key[multi_key].values).groupby(level=0).nunique() > 1
    print(f'{name:30s}: grup unggahan beruntun yang terpecah ke >1 fold = {split_grp.mean():.1%}')
""")
md(r"""
**Implikasi untuk notebook 02 (pembuatan fold):** di **KFold acak**, ±80% postingan validasi berasal dari user yang
sudah dikenal, padahal di test hanya ±40%. Skor CV akan terlalu optimis, dan bobot ensemble/stacking yang dioptimasi
pada OOF akan terlalu mengandalkan fitur user. **GroupKFold** ekstrem ke arah sebaliknya (0%). **Blok waktu**
menghasilkan kondisi paling mirip test (±40%) sekaligus menghormati urutan waktu (drift) → **direkomendasikan**.
""")
md("### E4. Atribut user lain: `photo_count`, `ispro`, umur akun")
code(r"""
print('photo_count & ispro konstan per user?',
      (tr.groupby('Uid').photo_count.nunique() <= 1).all(), (tr.groupby('Uid').ispro.nunique() <= 1).all(),
      '→ snapshot profil, bukan per postingan')
ft = tr['first_taken']
valid = (ft.dt.year >= 1990) & (ft <= tr['post_dt']) & ~tr['photo_firstdatetaken'].fillna('').str.startswith('2000-01-01 00:00:0')
tr['acct_age_days'] = np.where(valid, (tr['post_dt'] - ft).dt.days, np.nan)

fig, axes = plt.subplots(1, 3, figsize=(17, 4))
b = pd.qcut(np.log10(tr['photo_count']), 10, duplicates='drop')
tr.groupby(b, observed=True)['label'].mean().plot(ax=axes[0], marker='o', color=PAL[0]); axes[0].set_title('E4. mean label per desil log10(photo_count)')
axes[0].tick_params(axis='x', rotation=45)
sns.boxplot(data=tr, x='ispro', y='label', ax=axes[1], color=PAL[1], fliersize=1); axes[1].set_title('E4. label vs akun Pro')
b2 = pd.qcut(tr['acct_age_days'], 10, duplicates='drop')
tr.groupby(b2, observed=True)['label'].mean().plot(ax=axes[2], marker='o', color=PAL[2]); axes[2].set_title('E4. mean label per desil umur akun (hari)')
axes[2].tick_params(axis='x', rotation=45)
plt.tight_layout(); savefig('E4_user_attrs'); plt.show()
print('Spearman: photo_count', round(rho(tr.photo_count, tr.label), 3), '| ispro', round(rho(tr.ispro, tr.label), 3),
      '| umur akun', round(rho(tr.acct_age_days, tr.label), 3), f'(umur akun valid: {valid.mean():.1%})')
""")

# ---------------- F ----------------
md("## F. Lokasi (geotag)")
code(r"""
g = tr[tr.has_geo]
print(f'postingan dengan geotag: {tr.has_geo.mean():.1%} ({len(g):,})')
print('Geoaccuracy (hanya yang ber-geo):', g['geoacc'].value_counts().sort_index(ascending=False).to_dict())
u, p = stats.mannwhitneyu(tr.loc[tr.has_geo, 'label'], tr.loc[~tr.has_geo, 'label'])
print(f'mean label: ber-geo {g.label.mean():.2f} vs tanpa geo {tr.loc[~tr.has_geo, "label"].mean():.2f} (Mann-Whitney p={p:.1e})')

fig, axes = plt.subplots(1, 2, figsize=(17, 5), gridspec_kw={'width_ratios': [2.2, 1]})
sc = axes[0].scatter(g['lon'], g['lat'], c=g['label'], s=4, cmap='viridis', alpha=0.7)
axes[0].set_xlim(-180, 180); axes[0].set_ylim(-60, 80); axes[0].set_xlabel('longitude'); axes[0].set_ylabel('latitude')
axes[0].set_title('F1. Sebaran postingan ber-geotag (warna = label)'); plt.colorbar(sc, ax=axes[0], label='label')
sns.boxplot(data=tr, x='has_geo', y='label', ax=axes[1], color=PAL[1], fliersize=1); axes[1].set_title('F1. label: tanpa vs dengan geotag')
plt.tight_layout(); savefig('F1_geo'); plt.show()
""")

# ---------------- G ----------------
md("## G. Teks: judul, tag, deskripsi")
code(r"""
camera_title = tr['Title'].fillna('').str.match(r'^\s*(img|dsc|dscn|dscf|dcim|p\d{3}|_mg|sam|gopr|photo)[\s_-]*\d+', case=False)
tr['camera_title'] = camera_title
print(f'judul kosong: {(~tr.has_title).mean():.1%} | judul nama file kamera (IMG_1234, DSC_0001, ...): {camera_title.mean():.1%} | '
      f'judul berisi URL: {tr.Title.fillna("").str.contains("http|www", case=False).mean():.1%}')
print(f'user_description berisi HTML/entity: {tr.user_description.fillna("").str.contains("<a |<br|&quot;|&amp;|&#", case=False).mean():.1%}')
print(f'karakter non-ASCII di judul: {tr.Title.fillna("").str.contains(r"[^\x00-\x7f]").mean():.1%} (sudah hilang dari sumber)')

fig, axes = plt.subplots(1, 3, figsize=(17, 4))
sns.histplot(tr['n_tags'], bins=75, ax=axes[0], color=PAL[0]); axes[0].set_title('G1. Jumlah tag per postingan')
bt = pd.cut(tr['n_tags'], [0, 2, 5, 10, 15, 20, 30, 40, 50, 75])
tr.groupby(bt, observed=True)['label'].mean().plot(ax=axes[1], marker='o', color=PAL[3]); axes[1].set_title('G1. mean label per jumlah tag')
axes[1].tick_params(axis='x', rotation=45)
bw = pd.cut(tr['title_words'], [-1, 0, 1, 2, 3, 5, 8, 12, 60])
tr.groupby(bw, observed=True)['label'].mean().plot(ax=axes[2], marker='o', color=PAL[2]); axes[2].set_title('G1. mean label per jumlah kata judul')
axes[2].tick_params(axis='x', rotation=45)
plt.tight_layout(); savefig('G1_text_len'); plt.show()

flags = ['has_title', 'camera_title', 'has_user_desc', 'has_loc_desc', 'has_pathalias', 'has_timezone']
display(pd.DataFrame({f: tr.groupby(f)['label'].mean() for f in flags}).T.rename(columns={False: 'mean label: tidak', True: 'mean label: ya'})
        .assign(**{'proporsi ya': [tr[f].mean() for f in flags]}).round(3))
""")
code(r"""
tags = tr[['Alltags', 'label']].assign(tag=tr['Alltags'].str.lower().str.split()).explode('tag').drop_duplicates()
tstat = tags.groupby('tag')['label'].agg(['size', 'mean'])
print(f'tag unik: {len(tstat):,} | tag yang muncul ≥ 50×: {(tstat["size"] >= 50).sum():,}')
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
tstat['size'].nlargest(25).sort_values().plot.barh(ax=axes[0], color=PAL[0]); axes[0].set_title('G2. 25 tag paling sering')
fr = tstat[tstat['size'] >= 50]
fr['mean'].nsmallest(15).sort_values(ascending=False).plot.barh(ax=axes[1], color=PAL[3]); axes[1].set_title('G2. Tag dengan mean label terendah (≥50×)')
fr['mean'].nlargest(15).sort_values().plot.barh(ax=axes[2], color=PAL[2]); axes[2].set_title('G2. Tag dengan mean label tertinggi (≥50×)')
plt.tight_layout(); savefig('G2_tags'); plt.show()

# Perkiraan panjang token CLIP (maks 77 token) untuk input "judul + tag" (±1,3 token BPE per kata)
approx_tok = ((tr['title_words'] + tr['n_tags']) * 1.3).round()
print(f'perkiraan "judul + tag" melebihi 77 token CLIP: {(approx_tok > 75).mean():.1%} postingan')
""")
md(r"""
**Implikasi:** jumlah tag adalah salah satu fitur sederhana terkuat (user yang aktif memberi tag cenderung lebih
populer). Teks input CLIP sebagian akan terpotong di 77 token → di notebook 03 susun input sebagai
`judul + tag terpenting dulu`, atau rata-ratakan embedding beberapa potongan.
Judul nama file kamera (`IMG_1234`) dan HTML di deskripsi user perlu dibersihkan, dan bisa dijadikan flag.
""")

# ---------------- H ----------------
md("## H. Gambar")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
mx = np.maximum(tr.orig_w, tr.orig_h)
print('sisi terpanjang:', mx.value_counts().head(3).to_dict(), '| grayscale:', (tr.orig_mode == 'L').sum())
sns.histplot(np.log2(tr['aspect']), bins=80, ax=axes[0], color=PAL[0]); axes[0].set_xlabel('log2(lebar/tinggi)  (0 = persegi, >0 = landscape)')
axes[0].set_title('H1. Rasio aspek')
ba = pd.cut(tr['aspect'], [0, 0.7, 0.9, 1.1, 1.4, 1.6, 2.5, 25])
tr.groupby(ba, observed=True)['label'].mean().plot(ax=axes[1], marker='o', color=PAL[3]); axes[1].set_title('H1. mean label per rasio aspek')
axes[1].tick_params(axis='x', rotation=45)
bb = pd.qcut(tr['orig_bytes'], 10)
tr.groupby(bb, observed=True)['label'].mean().plot(ax=axes[2], marker='o', color=PAL[2]); axes[2].set_title('H1. mean label per desil ukuran file JPEG')
axes[2].tick_params(axis='x', rotation=45)
plt.tight_layout(); savefig('H1_image_meta'); plt.show()
""")
code(r"""
from scipy import ndimage
def img_stats(pid):
    im = Image.open(IMG_DIR / f'{pid}.jpg').convert('RGB')
    a = np.asarray(im, dtype=np.float32)
    gray = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b
    hsv = np.asarray(im.convert('HSV'), dtype=np.float32)
    return {'brightness': gray.mean(), 'contrast': gray.std(), 'saturation': hsv[..., 1].mean(),
            'colorfulness': np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2),
            'sharpness': ndimage.laplace(gray).var()}

sub = tr if N_IMG_STATS is None else tr.sample(min(N_IMG_STATS, len(tr)), random_state=SEED)
vis = pd.DataFrame([img_stats(p) for p in sub['Pid']], index=sub.index)
vis['log_sharpness'] = np.log1p(vis.pop('sharpness'))
vis['label'] = sub['label']
print(f'statistik visual dari {len(vis):,} foto train')
display(vis.drop(columns='label').apply(lambda c: rho(c, vis.label)).round(3).to_frame('Spearman vs label').T)

fig, axes = plt.subplots(1, 5, figsize=(20, 3.6))
for ax, c in zip(axes, ['brightness', 'contrast', 'saturation', 'colorfulness', 'log_sharpness']):
    vis.groupby(pd.qcut(vis[c], 10, duplicates='drop'), observed=True)['label'].mean().reset_index(drop=True).plot(ax=ax, marker='o', color=PAL[4])
    ax.set_title(f'H2. {c}'); ax.set_xlabel('desil'); ax.set_ylabel('mean label')
plt.tight_layout(); savefig('H2_visual_stats'); plt.show()
""")
code(r"""
groups = {'rendah (≤ P10)': tr[tr.label <= tr.label.quantile(0.10)],
          'sedang (P45–P55)': tr[tr.label.between(tr.label.quantile(0.45), tr.label.quantile(0.55))],
          'tinggi (≥ P90)': tr[tr.label >= tr.label.quantile(0.90)]}
fig, axes = plt.subplots(3, 7, figsize=(21, 9.5))
for r, (name, g) in enumerate(groups.items()):
    ex = g.sample(7, random_state=SEED)
    for c, (_, row) in enumerate(ex.iterrows()):
        ax = axes[r, c]
        ax.imshow(Image.open(IMG_DIR / f'{row.Pid}.jpg')); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'{row.label:.2f} | {row.Concept}', fontsize=9)
        if c == 0: ax.set_ylabel(name, fontsize=12, fontweight='bold')
plt.suptitle('H3. Contoh foto per rentang skor (judul: label | Concept)', fontsize=14)
plt.tight_layout(); savefig('H3_photo_grid'); plt.show()
""")
md(r"""
**Implikasi:** foto asli sudah kecil (≤500 px) sehingga cocok langsung untuk CLIP (input 224 px). Statistik visual
sederhana hanya berkorelasi lemah dengan label; informasi visual yang berguna lebih banyak berasal dari **isi/semantik**
foto, yang ditangkap embedding CLIP (notebook 03).
""")

# ---------------- I ----------------
md("## I. Korelasi fitur sederhana dengan label (Spearman)")
code(r"""
tr['log_photo_count'] = np.log10(tr['photo_count'])
tr['user_posts_in_sample'] = tr.groupby('Uid')['Uid'].transform('size')
num = ['n_tags', 'title_words', 'title_chars', 'log_photo_count', 'ispro', 'acct_age_days', 'user_posts_in_sample',
       'has_geo', 'geoacc', 'has_user_desc', 'has_loc_desc', 'has_pathalias', 'has_timezone', 'camera_title',
       'hour_utc', 'dow', 'aspect', 'orig_bytes']
C = tr[num + ['label']].astype(float).corr(method='spearman')
r_label = C['label'].drop('label').sort_values(key=abs, ascending=False)
fig, axes = plt.subplots(1, 2, figsize=(18, 7), gridspec_kw={'width_ratios': [1, 1.6]})
r_label.sort_values().plot.barh(ax=axes[0], color=[PAL[2] if v > 0 else PAL[3] for v in r_label.sort_values()])
axes[0].set_title('I1. Spearman ρ fitur vs label'); axes[0].axvline(0, color='k', lw=0.8)
mask = np.triu(np.ones_like(C, dtype=bool))
sns.heatmap(C, mask=mask, cmap='RdBu_r', center=0, vmin=-1, vmax=1, ax=axes[1], annot=True, fmt='.2f', annot_kws={'size': 7})
axes[1].set_title('I2. Matriks korelasi Spearman')
plt.tight_layout(); savefig('I_correlation'); plt.show()
""")

# ---------------- J ----------------
md("## J. Train vs test (holdout temporal)")
code(r"""
te['log_photo_count'] = np.log10(te['photo_count'])
rows = []
for c in ['label', 'n_tags', 'title_words', 'log_photo_count']:
    ks = stats.ks_2samp(tr[c].dropna(), te[c].dropna())
    rows.append({'fitur': c, 'mean train': tr[c].mean(), 'mean test': te[c].mean(), 'KS stat': ks.statistic, 'p-value': ks.pvalue})
display(pd.DataFrame(rows).set_index('fitur').round(4))
print(f'postingan test yang user-nya ada di train: {te.Uid.isin(set(tr.Uid)).mean():.1%} | '
      f'user test yang baru: {(~pd.Series(te.Uid.unique()).isin(set(tr.Uid))).mean():.1%}')

fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
sns.kdeplot(tr.label, ax=axes[0], label='train', fill=True); sns.kdeplot(te.label, ax=axes[0], label='test', fill=True)
axes[0].legend(); axes[0].set_title('J1. Distribusi label train vs test')
cat = pd.DataFrame({'train': tr.Category.value_counts(normalize=True), 'test': te.Category.value_counts(normalize=True)}).sort_values('train')
cat.plot.barh(ax=axes[1]); axes[1].set_title('J2. Proporsi Category train vs test'); axes[1].set_xlabel('proporsi')
plt.tight_layout(); savefig('J_train_vs_test'); plt.show()
chi = stats.chi2_contingency(pd.crosstab(df.split, df.Category))
print(f'Chi-square Category vs split: p={chi[1]:.1e}')
shift = (cat['test'] - cat['train']).sort_values()
display(pd.DataFrame({'train': cat['train'], 'test': cat['test'], 'selisih (poin %)': shift * 100}).loc[shift.index]
        .style.format({'train': '{:.1%}', 'test': '{:.1%}', 'selisih (poin %)': '{:+.1f}'}))
""")
md(r"""
**Interpretasi:** distribusi **label** train dan test hampir sama (KS statistic kecil; p kecil hanya karena n besar),
tetapi **komposisi kategori bergeser secara musiman**: `Holiday&Celebrations` jauh lebih banyak di train
(Halloween, Natal, Tahun Baru jatuh di periode train), sedangkan `Whether&Season` (musim dingin) dan beberapa kategori
lain naik di test. Ini contoh nyata *concept drift* yang hanya terlihat karena split berdasarkan waktu.
Karena data hanya mencakup ±1 tahun, model tidak bisa belajar pola musiman tahunan secara utuh; fitur bulan perlu
dipakai hati-hati dan error per kategori dianalisis di notebook 07.
""")

# ---------------- K ----------------
md(r"""
## K. Ringkasan temuan & tindakan

> Angka dihitung dari data train (40.000), kecuali baris 14–15. Notebook ini deterministik, jadi angkanya sama setiap dijalankan.

| # | Temuan | Tindakan |
|---|---|---|
| 1 | Nilai kosong ditulis dengan 4 cara (`""`, `"0"`, `None`, string `"None"`); geotag hanya **11,3%**; `location_description` 61% kosong, `user_description` 45%, timezone 37% | seragamkan → NaN + flag `has_*` (notebook 02) |
| 2 | `Mediastatus` konstan, `Ispublic` 4 baris saja bernilai 0, `photo_firstdate` 99% kosong; `Mediatype` video hanya 61 postingan | buang 3 kolom pertama; `is_video` sebagai flag |
| 3 | `photo_firstdatetaken`: 9% sebelum 1990 (placeholder 1800/1900), placeholder `2000-01-01 00:00:0x`, 1,5% setelah tanggal posting | anggap tidak valid → NaN + flag; umur akun valid untuk 87% postingan |
| 4 | Label hampir simetris (skew 0,39, kurtosis 0,23), rentang 1,0–16,55; **diskret di skor rendah** (919 nilai unik; 10 nilai terbanyak = 11% data; minimum 1,0 = 1 view/hari) | MAE ekstrem bawah (≤ P10 = 3,46) dan atas (≥ P90 = 9,70) dilaporkan terpisah |
| 5 | Label berbeda signifikan antar kategori: efek kecil di Category (ε² = 0,03), besar di **Concept (ε² = 0,28)**; 654 Concept, 36% punya < 20 postingan; hierarki ketat Concept → Subcategory → Category | target encoding fold-safe + smoothing bertingkat (Concept ← Subcategory ← Category) atau kategori native CatBoost |
| 6 | Volume postingan naik ±4× dari Maret 2015 ke akhir periode; rata-rata label turun pelan (±6,9 → ±6,2–6,4); jam/hari hampir tidak berpengaruh (|ρ| ≤ 0,03) | fitur waktu tetap dimasukkan tapi diharapkan lemah; analisis error per bulan |
| 7 | **Identitas user menjelaskan 91% variansi label** (user ≥2 postingan); std label di dalam user 0,46 vs 2,47 keseluruhan; rata-rata postingan lain user saja sudah memberi SRC 0,93 | fitur riwayat user (mean/std/count, smoothing) **wajib fold-safe**; fallback untuk user baru |
| 8 | KFold acak: ±80% postingan validasi dari user yang dikenal dan 91% grup unggahan beruntun terpecah antar fold (bocor); test hanya 40,5% | **fold blok waktu** (5 blok berurutan): ±40% user dikenal, hanya 5% grup unggahan beruntun terpecah → dipakai di notebook 02 |
| 9 | 25% postingan train adalah unggahan beruntun (judul + tag sama, user sama; std label di dalamnya 0,15); 40 postingan punya foto identik (19 grup, tidak ada yang lintas train/test) | tertangani oleh fold blok waktu; dicatat di laporan |
| 10 | Fitur sederhana terkuat: jumlah tag (ρ = 0,35), punya deskripsi user (0,19), akun Pro (0,16); user yang sangat produktif justru per-postingannya kurang populer (ρ = −0,16); `photo_count` lemah (−0,04) | masuk fitur dasar notebook 02 |
| 11 | Postingan ber-geotag lebih populer (7,15 vs 6,31) | `has_geo` + koordinat; Geoaccuracy hanya berarti bila ada geotag |
| 12 | 12% judul berupa nama file kamera (`IMG_1234`; mean label 5,47 vs 6,53), 3,6% judul kosong, 1,2% berisi URL, 28% deskripsi user berisi HTML | pembersihan teks + flag `camera_title` |
| 13 | ±8% "judul + tag" melebihi 77 token CLIP | susun input teks CLIP dengan prioritas / potong (notebook 03) |
| 14 | Foto ≤500 px; statistik visual sederhana (brightness, kontras, saturasi, colorfulness, ketajaman) hampir tidak berkorelasi (|ρ| < 0,02) | informasi visual diambil dari embedding CLIP (semantik), statistik sederhana opsional |
| 15 | Train vs test: distribusi label mirip, tetapi **komposisi kategori bergeser musiman** (Holiday 20% → 11%); 59,5% postingan test (72,5% user test) adalah user baru | evaluasi dipisah user lama vs user baru, dan per kategori (notebook 07) |
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'language_info': {'name': 'python'}, 'colab': {'provenance': []}})
out = Path(sys.argv[1]) / 'notebooks' / '01_eda.ipynb'
nbf.write(nb, out)
print('wrote', out)
