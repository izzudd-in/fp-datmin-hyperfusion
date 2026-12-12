"""Builds notebooks/03_feature_extraction.ipynb (run: python build_nb03.py <repo_root>)."""
import sys
from pathlib import Path
import nbformat as nbf
sys.path.insert(0, str(Path(__file__).parent))
from nbcommon import STALE

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 03 — Ekstraksi Fitur Multimodal

**Penanggung jawab:** Anggota 2 · **Runtime Colab:** **GPU** (T4 cukup; ±30–40 menit) · **Butuh:** hasil notebook 00 & 02

**Runtime → Change runtime type → T4 GPU**, lalu *Run all* dan izinkan akses Google Drive.

Notebook ini dijalankan **sekali**. Hasilnya dipakai notebook 04–07 dan Streamlit.

| Fitur | Cara | Dimensi |
|---|---|---|
| Visual | **CLIP ViT-L/14** image embedding (L2-normalized) | 768 → PCA 64 |
| Teks | CLIP text embedding dari `text_clip` (judul bersih + tag; dipotong 77 token) | 768 → PCA 64 |
| Teks (leksikal) | TF-IDF `text_clip` → TruncatedSVD (pengganti ringan GloVe di paper) | 64 |
| Cross-modal | kemiripan cosine gambar–teks, gambar–Concept, gambar–Subcategory, teks–Concept, peringkat Subcategory asli menurut gambar (zero-shot) | 6 |

**Kenapa ViT-L/14, bukan ViT-B/16 (512-d) seperti paper?** Embedding CLIP yang lebih besar umumnya lebih kaya
(akurasi *linear probe* lebih tinggi di hampir semua benchmark), dan isi postingan (gambar & teks) adalah satu-satunya
petunjuk untuk user baru, kelompok tersulit di run sebelumnya (SRC 0,65 vs 0,86 user lama). Biayanya hanya waktu
ekstraksi ±3× lebih lama. Model bisa diganti lewat `CLIP_MODEL`; notebook lain dan aplikasi Streamlit mengikuti otomatis.

**Semua transformasi yang di-*fit*** (PCA, TF-IDF, SVD) **hanya di-fit pada data train** (tanpa label), lalu diterapkan
ke test, supaya tidak ada informasi test yang bocor.

**Kenapa statistik visual sederhana (brightness, kontras, dll.) tidak dipakai:** EDA notebook 01 bagian H2
menunjukkan korelasinya dengan label hampir nol (|ρ| < 0,02). Informasi visual yang berguna ada di *isi* foto,
yang ditangkap CLIP.
""")

md("## 0. Konfigurasi")
code(r"""
import os, sys, re, json, zipfile, pickle, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from PIL import Image
import torch
warnings.filterwarnings('ignore')

# ---------------- Pengaturan ----------------
N_SAMPLE    = 50_000
SEED        = 42
CLIP_MODEL  = 'openai/clip-vit-large-patch14'  # 768-d; versi paper: 'openai/clip-vit-base-patch16' (512-d, ±3× lebih cepat)
BATCH_SIZE  = 128
N_PCA       = 64       # dimensi PCA untuk embedding gambar & teks
N_SVD       = 64       # dimensi SVD untuk TF-IDF
LIMIT       = None     # mis. 500 untuk uji cepat (hasil TIDAK disimpan kalau LIMIT diisi)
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
FEAT_DIR, MODEL_DIR = DATA_DIR / 'features', DATA_DIR / 'models'
FIG_DIR = DATA_DIR / 'reports' / 'figures' / '03_features'
for d in (FEAT_DIR, MODEL_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '(TIDAK ADA GPU: Runtime → Change runtime type → GPU)')
torch.manual_seed(SEED)
sns.set_theme(style='whitegrid'); plt.rcParams.update({'figure.dpi': 100, 'axes.titleweight': 'bold'})
def savefig(name):
    plt.savefig(FIG_DIR / f'{name}.png', dpi=150, bbox_inches='tight')
""")

md("### Data & foto")
code(r"""
base = pd.read_parquet(FEAT_DIR / 'base.parquet')          # dari notebook 02, urut t_rank
if LIMIT:
    base = base.groupby('split', group_keys=False).apply(lambda g: g.head(LIMIT // 2)).reset_index(drop=True)
is_tr = (base.split == 'train').values
print('postingan:', len(base), '| train', is_tr.sum(), '| test', (~is_tr).sum())

IMG_DIR = SAMPLE_DIR / 'images'
if IN_COLAB:
    IMG_DIR = Path(f'/content/sample_{N_SAMPLE // 1000}k/images')
    if not IMG_DIR.exists() or sum(1 for _ in IMG_DIR.glob('*.jpg')) < N_SAMPLE:
        print('unzip foto ke /content ...')
        with zipfile.ZipFile(SAMPLE_DIR / 'images.zip') as z:
            z.extractall(IMG_DIR.parent)
missing = [p for p in base.Pid if not (IMG_DIR / f'{p}.jpg').exists()]
print('foto ditemukan:', len(base) - len(missing), '| hilang:', len(missing))
assert not missing
""")

md(r"""
## 1. Model CLIP

Preprocessing gambar = standar CLIP: resize sisi terpendek ke 224 px (bicubic), center crop 224×224, normalisasi
mean/std CLIP. Inference memakai half precision (fp16) di GPU.
""")
code(r"""
from transformers import CLIPModel, CLIPTokenizerFast
import torchvision.transforms as T

model = CLIPModel.from_pretrained(CLIP_MODEL, torch_dtype=torch.float16 if DEVICE == 'cuda' else torch.float32).to(DEVICE).eval()
tokenizer = CLIPTokenizerFast.from_pretrained(CLIP_MODEL)
IMG_SIZE = model.config.vision_config.image_size
EMB_DIM = model.config.projection_dim
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
transform = T.Compose([T.Resize(IMG_SIZE, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(IMG_SIZE),
                       T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
print(CLIP_MODEL, '| input', IMG_SIZE, 'px | embedding', EMB_DIM, '-d')

def _emb(out):
    # transformers lama mengembalikan tensor, versi baru bisa mengembalikan objek output
    if torch.is_tensor(out):
        return out
    for k in ('image_embeds', 'text_embeds', 'pooler_output'):
        if getattr(out, k, None) is not None:
            return getattr(out, k)
    raise TypeError(type(out))

def l2norm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)

@torch.no_grad()
def encode_texts(texts, bs=512):
    out = []
    for i in range(0, len(texts), bs):
        tok = tokenizer(list(texts[i:i + bs]), padding=True, truncation=True, max_length=77, return_tensors='pt').to(DEVICE)
        out.append(_emb(model.get_text_features(**tok)).float().cpu().numpy())
    return l2norm(np.concatenate(out))
""")

md("## 2. Embedding gambar")
code(r"""
class ImgDS(torch.utils.data.Dataset):
    def __init__(self, pids): self.pids = list(pids)
    def __len__(self): return len(self.pids)
    def __getitem__(self, i):
        return transform(Image.open(IMG_DIR / f'{self.pids[i]}.jpg').convert('RGB'))

CKPT = FEAT_DIR / '_clip_img_ckpt.npy'   # checkpoint: kalau runtime terputus, embedding gambar tidak dihitung ulang
if CKPT.exists() and not LIMIT and np.load(CKPT, mmap_mode='r').shape[0] == len(base):
    img_emb = np.load(CKPT).astype(np.float32)
    print('embedding gambar dimuat dari checkpoint')
else:
    dl = torch.utils.data.DataLoader(ImgDS(base.Pid), batch_size=BATCH_SIZE, shuffle=False,
                                     num_workers=(os.cpu_count() or 2) if IN_COLAB else 0, pin_memory=DEVICE == 'cuda')
    out, t0 = [], time.time()
    with torch.no_grad():
        for i, x in enumerate(dl):
            x = x.to(DEVICE, non_blocking=True).to(model.dtype)
            out.append(_emb(model.get_image_features(pixel_values=x)).float().cpu().numpy())
            if i % 20 == 0:
                done = min((i + 1) * BATCH_SIZE, len(base))
                print(f'  {done:6d}/{len(base)}  ({done / (time.time() - t0):.0f} foto/detik)', flush=True)
    img_emb = l2norm(np.concatenate(out))
    if not LIMIT:
        np.save(CKPT, img_emb.astype(np.float16))
    print(f'selesai dalam {time.time() - t0:.0f} s')
print('img_emb:', img_emb.shape)
""")

md(r"""
## 3. Embedding teks

Input: `text_clip` dari notebook 02 (judul bersih di depan, lalu tag). Tokenizer CLIP memotong di 77 token, jadi
bagian yang terpotong adalah tag paling belakang.
""")
code(r"""
t0 = time.time()
txt_emb = encode_texts(base['text_clip'].fillna('').tolist())
n_tok = np.array([len(x) for x in tokenizer(base['text_clip'].fillna('').tolist(), truncation=False)['input_ids']])
print(f'txt_emb: {txt_emb.shape} ({time.time() - t0:.0f} s) | teks terpotong (>77 token): {(n_tok > 77).mean():.1%}')

# Prompt kategori untuk fitur cross-modal & zero-shot
def prompt(x):
    return 'a photo of ' + x.replace('&', ', ').replace('_', ' ').lower()
names = {c: sorted(base[c].unique()) for c in ['Category', 'Subcategory', 'Concept']}
prompt_emb = {c: encode_texts([prompt(n) for n in v]) for c, v in names.items()}
print({c: e.shape for c, e in prompt_emb.items()})
""")

md("## 4. Fitur cross-modal")
code(r"""
cm = pd.DataFrame({'Pid': base['Pid'].values})
cm['sim_img_txt'] = (img_emb * txt_emb).sum(1)
for c, short in [('Concept', 'concept'), ('Subcategory', 'subcat')]:
    idx = base[c].map({n: i for i, n in enumerate(names[c])}).values
    cm[f'sim_img_{short}'] = (img_emb * prompt_emb[c][idx]).sum(1)
idx_c = base['Concept'].map({n: i for i, n in enumerate(names['Concept'])}).values
cm['sim_txt_concept'] = (txt_emb * prompt_emb['Concept'][idx_c]).sum(1)

# Zero-shot: peringkat Subcategory asli di antara semua Subcategory menurut gambar (0 = paling cocok)
S = img_emb @ prompt_emb['Subcategory'].T
idx_s = base['Subcategory'].map({n: i for i, n in enumerate(names['Subcategory'])}).values
true_sim = S[np.arange(len(S)), idx_s]
cm['subcat_rank_img'] = (S > true_sim[:, None]).sum(1) / (S.shape[1] - 1)
cm['subcat_margin_img'] = true_sim - S.max(1)

# Akurasi zero-shot Category dari gambar saja (cek kewarasan: CLIP "melihat" isi foto dengan benar)
Sc = img_emb @ prompt_emb['Category'].T
acc = (np.array(names['Category'])[Sc.argmax(1)] == base['Category'].values).mean()
print(f'akurasi zero-shot Category dari gambar: {acc:.1%} (tebakan acak: {1 / len(names["Category"]):.1%}, '
      f'kelas terbanyak: {base.Category.value_counts(normalize=True).iloc[0]:.1%})')
display(cm.describe().T.round(3))
""")

md(r"""
## 5. Reduksi dimensi (fit hanya di train)

- **PCA** pada embedding CLIP gambar & teks → 64 dimensi (untuk model pohon; model neural memakai embedding penuh).
- **TF-IDF** (`text_clip`, token = kata/tag, `min_df` = 5, sublinear tf) → **TruncatedSVD** 64 dimensi.
""")
code(r"""
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

pca_img = PCA(N_PCA, random_state=SEED).fit(img_emb[is_tr])
pca_txt = PCA(N_PCA, random_state=SEED).fit(txt_emb[is_tr])
img_p, txt_p = pca_img.transform(img_emb), pca_txt.transform(txt_emb)

tfidf = TfidfVectorizer(token_pattern=r'[^\s.,]+', min_df=5, max_features=50_000, sublinear_tf=True, dtype=np.float32)
X_tf_tr = tfidf.fit_transform(base.loc[is_tr, 'text_clip'].fillna(''))
svd = TruncatedSVD(N_SVD, random_state=SEED).fit(X_tf_tr)
tag_svd = svd.transform(tfidf.transform(base['text_clip'].fillna('')))

print(f'PCA gambar: {pca_img.explained_variance_ratio_.sum():.1%} variansi | PCA teks: {pca_txt.explained_variance_ratio_.sum():.1%} '
      f'| TF-IDF vocab {len(tfidf.vocabulary_):,} → SVD {svd.explained_variance_ratio_.sum():.1%}')
fig, ax = plt.subplots(figsize=(8, 3.5))
for name, p in [('PCA gambar', pca_img), ('PCA teks', pca_txt), ('SVD TF-IDF', svd)]:
    ax.plot(np.arange(1, len(p.explained_variance_ratio_) + 1), np.cumsum(p.explained_variance_ratio_), label=name)
ax.set_xlabel('jumlah komponen'); ax.set_ylabel('variansi kumulatif'); ax.legend(); ax.set_title('5. Variansi yang dipertahankan')
savefig('explained_variance'); plt.show()
""")

md("## 6. Cek cepat: seberapa informatif fitur baru? (Spearman vs label, train)")
code(r"""
y = base.loc[is_tr, 'label'].values
cm_cols = [c for c in cm.columns if c != 'Pid']
r_cm = pd.Series({c: stats.spearmanr(cm.loc[is_tr, c], y)[0] for c in cm_cols})
r_img = pd.Series([stats.spearmanr(img_p[is_tr, i], y)[0] for i in range(N_PCA)])
r_txt = pd.Series([stats.spearmanr(txt_p[is_tr, i], y)[0] for i in range(N_PCA)])
r_svd = pd.Series([stats.spearmanr(tag_svd[is_tr, i], y)[0] for i in range(N_SVD)])
fig, axes = plt.subplots(1, 2, figsize=(16, 4))
r_cm.sort_values().plot.barh(ax=axes[0], color='tab:purple'); axes[0].set_title('6. Fitur cross-modal: Spearman ρ vs label')
axes[1].plot(r_img.abs().values, 'o-', ms=3, label='PCA gambar'); axes[1].plot(r_txt.abs().values, 'o-', ms=3, label='PCA teks')
axes[1].plot(r_svd.abs().values, 'o-', ms=3, label='SVD TF-IDF'); axes[1].legend(); axes[1].set_xlabel('komponen ke-')
axes[1].set_ylabel('|ρ|'); axes[1].set_title('6. |Spearman ρ| tiap komponen vs label')
plt.tight_layout(); savefig('feature_correlation'); plt.show()
print('|ρ| maks: PCA gambar', round(r_img.abs().max(), 3), '| PCA teks', round(r_txt.abs().max(), 3), '| SVD', round(r_svd.abs().max(), 3))

# Ridge sederhana dari embedding saja (tanpa metadata) di fold 0 → gambaran kekuatan tiap modalitas
from sklearn.linear_model import Ridge
f = base['fold'].values
if (f >= 0).any() and not LIMIT:
    tr_i, va_i = np.where((f >= 0) & (f != 0))[0], np.where(f == 0)[0]
    rows = {}
    for name, X in [(f'gambar ({EMB_DIM})', img_emb), (f'teks CLIP ({EMB_DIM})', txt_emb), ('TF-IDF SVD (64)', tag_svd),
                    ('gambar + teks', np.hstack([img_emb, txt_emb]))]:
        p = Ridge(alpha=10).fit(X[tr_i], base.label.values[tr_i]).predict(X[va_i])
        rows[name] = {'SRC fold 0': stats.spearmanr(base.label.values[va_i], p)[0],
                      'MAE fold 0': np.abs(base.label.values[va_i] - p).mean()}
    display(pd.DataFrame(rows).T.round(4))
""")

md("## 7. Contoh: foto paling mirip dengan teksnya vs paling tidak mirip")
code(r"""
order = cm['sim_img_txt'].values.argsort()
fig, axes = plt.subplots(2, 6, figsize=(20, 7.5))
for r, (idxs, name) in enumerate([(order[-6:][::-1], 'paling cocok'), (order[:6], 'paling tidak cocok')]):
    for c, i in enumerate(idxs):
        ax = axes[r, c]; ax.imshow(Image.open(IMG_DIR / f'{base.Pid.iloc[i]}.jpg')); ax.axis('off')
        ax.set_title(f'{name}\nsim={cm.sim_img_txt.iloc[i]:.2f} | {base.text_clip.iloc[i][:35]}', fontsize=8)
plt.suptitle('7. Kemiripan gambar–teks menurut CLIP', fontsize=13); plt.tight_layout(); savefig('img_text_similarity'); plt.show()
""")

md("## 8. Simpan hasil")
code(r"""
if LIMIT:
    print('LIMIT diisi → mode uji, hasil tidak disimpan')
else:
    mm = cm.copy()
    for name, X in [('img_pca', img_p), ('txt_pca', txt_p), ('tag_svd', tag_svd)]:
        mm[[f'{name}_{i}' for i in range(X.shape[1])]] = X.astype(np.float32)
    mm.to_parquet(FEAT_DIR / 'multimodal.parquet', index=False)
    np.savez_compressed(FEAT_DIR / 'clip_embeddings.npz', pid=base['Pid'].values.astype(str),
                        img=img_emb.astype(np.float16), txt=txt_emb.astype(np.float16))
    pickle.dump({'pca_img': pca_img, 'pca_txt': pca_txt, 'tfidf': tfidf, 'svd': svd,
                 'prompt_names': names, 'prompt_emb': prompt_emb, 'clip_model': CLIP_MODEL},
                open(MODEL_DIR / 'multimodal_transforms.pkl', 'wb'))
    cfg = {'clip_model': CLIP_MODEL, 'emb_dim': int(EMB_DIM), 'n_pca': N_PCA, 'n_svd': N_SVD,
           'cross_modal_cols': cm_cols,
           'img_pca_cols': [f'img_pca_{i}' for i in range(N_PCA)], 'txt_pca_cols': [f'txt_pca_{i}' for i in range(N_PCA)],
           'tag_svd_cols': [f'tag_svd_{i}' for i in range(N_SVD)],
           'note': 'multimodal.parquet & clip_embeddings.npz berurutan sama dengan base.parquet (kunci: Pid)'}
    json.dump(cfg, open(FEAT_DIR / 'multimodal_config.json', 'w'), indent=2)
    if CKPT.exists():
        CKPT.unlink()
    for p in [FEAT_DIR / 'multimodal.parquet', FEAT_DIR / 'clip_embeddings.npz', FEAT_DIR / 'multimodal_config.json',
              MODEL_DIR / 'multimodal_transforms.pkl']:
        print(f'{str(p):80s} {p.stat().st_size / 1e6:7.2f} MB')
    print('multimodal.parquet:', mm.shape)
""")

md(r"""
### Cara memakai hasil ini

```python
base = pd.read_parquet(FEAT_DIR / 'base.parquet')
mm   = pd.read_parquet(FEAT_DIR / 'multimodal.parquet')        # urutan sama dengan base (cek: (mm.Pid == base.Pid).all())
emb  = np.load(FEAT_DIR / 'clip_embeddings.npz')                # emb['img'], emb['txt']: (50000, EMB_DIM) float16
cfg  = json.load(open(FEAT_DIR / 'multimodal_config.json'))
```

## 9. Ringkasan

""" + STALE + r"""**Ekstraksi**
- Model `openai/clip-vit-base-patch16` (input 224 px, embedding 512-d). Semua 50.000 foto ditemukan (0 hilang);
  embedding gambar selesai dalam 358 detik di Tesla T4 (±140 foto/detik), teks 50 detik.
- 16,6% teks (`text_clip`) melebihi 77 token dan terpotong. Yang hilang hanya tag paling belakang, karena judul
  ditaruh di depan.
- **Cek kewarasan:** akurasi zero-shot Category dari gambar saja 26,6%, jauh di atas tebakan acak (9,1%) dan kelas
  terbanyak (22,0%). Artinya CLIP memang "melihat" isi foto. Angkanya tidak tinggi karena kategori Flickr ditentukan
  dari teks/tag, tidak murni dari tampilan foto: kemiripan teks–Concept (rata-rata 0,53) jauh lebih tinggi daripada
  gambar–Concept (0,24).

**Reduksi dimensi** (di-fit hanya pada train)

| Sumber | Dimensi | Variansi yang terwakili | \|ρ\| maks satu komponen vs label |
|---|---|---|---|
| PCA embedding gambar | 512 → 64 | 59,7% | 0,155 |
| PCA embedding teks | 512 → 64 | 54,1% | 0,244 |
| TF-IDF tag/judul (22.901 kata) → SVD | 64 | 13,9% | 0,197 |

**Daya prediksi tiap embedding** (Ridge, fold 0)

| Embedding | SRC | MAE |
|---|---|---|
| gambar (512) | 0,340 | 1,945 |
| teks CLIP (512) | 0,498 | 1,777 |
| TF-IDF SVD (64) | 0,254 | 2,065 |
| gambar + teks | **0,526** | **1,740** |

**Kesimpulan:**
1. **Teks lebih prediktif daripada gambar** (SRC 0,498 vs 0,340). Gabungan keduanya hanya sedikit lebih baik dari teks
   saja (0,526) karena embedding gambar dan teks CLIP berada di ruang yang sama, sehingga informasinya banyak tumpang
   tindih. Pola yang sama muncul di ablasi notebook 04 (visual menambah +0,025 SRC di atas metadata, teks +0,034).
2. Tiap komponen sendirian lemah (|ρ| ≤ 0,24); kekuatannya muncul saat digabung, dan dengan model non-linear.
3. Output: `multimodal.parquet` (50.000 × 199: Pid + 64 PCA gambar, 64 PCA teks, 64 SVD tag, 6 fitur cross-modal),
   `clip_embeddings.npz` (512-d penuh untuk model neural di notebook 06), dan `multimodal_transforms.pkl`
   (PCA/TF-IDF/SVD untuk aplikasi Streamlit).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'language_info': {'name': 'python'}, 'colab': {'provenance': []}, 'accelerator': 'GPU'})
out = Path(sys.argv[1]) / 'notebooks' / '03_feature_extraction.ipynb'
nbf.write(nb, out)
print('wrote', out)
