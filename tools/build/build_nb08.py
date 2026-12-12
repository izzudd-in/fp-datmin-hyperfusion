"""Builds notebooks/08_app_bundle.ipynb (paket data & model untuk aplikasi Streamlit)."""
import sys
from pathlib import Path
import nbformat as nbf
sys.path.insert(0, str(Path(__file__).parent))
from nbcommon import SETUP, LOAD

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 08 — Paket aplikasi Streamlit (`app_bundle.zip`)

**Penanggung jawab:** Anggota 2 · **Runtime Colab:** CPU · ±10 menit · **Butuh:** hasil notebook 02–07

*Run all*, izinkan akses Google Drive.

Notebook ini **tidak melatih apa pun**. Ia mengumpulkan hasil notebook 02–07 ke format yang aman dibuka di laptop
mana pun (model LightGBM sebagai teks, matriks sebagai numpy, tabel sebagai parquet), lalu menyimpannya sebagai
`MyDrive/SEM7/fp-datmin-50k/app_bundle.zip`. Zip itu diekstrak ke folder `app/bundle/` di repo, lalu aplikasi dijalankan dengan
`streamlit run app/streamlit_app.py` (lihat `app/README.md`).

| File | Isi |
|---|---|
| `lgbm_fold{0..4}.txt` | 5 model LightGBM "semua fitur" notebook 06 (prediksi live = rata-rata kelimanya) |
| `features.json` | urutan fitur, kelompok modalitas, level kategori, konstanta preprocessing, kuantil label train |
| `transforms.npz` | PCA gambar & teks, TF-IDF + SVD, embedding prompt kategori (CLIP) |
| `train_rows.parquet` | 40 ribu baris train untuk target encoding per fold |
| `users.parquet` | profil, aktivitas terakhir, dan riwayat 305 ribu (`uh_*`) tiap user |
| `test_posts.parquet` | 10 ribu postingan test + prediksi ensemble akhir & 6 model |
| `photos/` | foto asli 2.000 postingan test (acak) |
| `parity.parquet` | fitur training persis untuk 200 postingan × 5 fold (uji kesamaan fitur aplikasi) |
| `reports/` | tabel hasil skenario 02, 04, 05, 06, 07 |
""")
md("## 0. Konfigurasi & data")
code("NB_NAME = '08_app_bundle'\n" + SETUP.strip())
code(LOAD.strip())
code(r"""
import shutil
import lightgbm as lgb

OUT = Path('/content/app_bundle') if IN_COLAB else DATA_DIR / '_app_bundle'   # disk lokal dulu (ribuan file kecil)
ZIP_PATH = DATA_DIR.parent / 'app_bundle.zip'
shutil.rmtree(OUT, ignore_errors=True)
(OUT / 'photos').mkdir(parents=True); (OUT / 'reports').mkdir()
N_PHOTOS, N_PARITY = 2000, 200
names = json.load(open(REPORT_DIR / '06_models_list.json'))['models']
art = pickle.load(open(MODEL_DIR / 'preprocess_full.pkl', 'rb'))
mmt = pickle.load(open(MODEL_DIR / 'multimodal_transforms.pkl', 'rb'))
print('model notebook 06:', names)
""")

md("## 1. Model LightGBM (format teks)")
code(r"""
skl_models = []
for k in range(N_FOLDS):
    m = pickle.load(open(MODEL_DIR / '06' / f'lightgbm_fold{k}.pkl', 'rb'))
    m.booster_.save_model(str(OUT / f'lgbm_fold{k}.txt'), num_iteration=m.best_iteration_)
    skl_models.append(m)
    print(f'fold {k}: {m.best_iteration_} iterasi')
feature_names = skl_models[0].booster_.feature_name()
assert feature_names == ALL, 'urutan fitur model ≠ ALL'
""")

md("## 2. Konfigurasi fitur & transformasi multimodal")
code(r"""
GROUPS = {'riwayat user': USER_HIST, 'lokasi': GEO, 'metadata lainnya': [c for c in META if c not in USER_HIST + GEO],
          'visual': VISUAL, 'teks': TEXT, 'cross-modal': CROSS}
assert sorted(sum(GROUPS.values(), [])) == sorted(ALL), 'kelompok modalitas tidak menutup semua fitur'
T0 = int(data.loc[~IS_TR, 'post_ts'].min())
feat = {'feature_names': feature_names, 'groups': GROUPS, 'cat_levels': cfg['cat_levels'],
        'user_m': cfg['user_m'], 'cat_m': cfg['cat_m'], 'min_year': cfg['min_year'], 't0': T0,
        'low_thr': LOW_T, 'high_thr': HIGH_T, 'label_quantiles': np.quantile(Y_TR, np.linspace(0, 1, 101)).tolist(),
        'uh_global_mean': float(art['uh_global_mean']), 'model_names': names, 'clip_model': mcfg['clip_model']}
json.dump(feat, open(OUT / 'features.json', 'w'), indent=1, default=float)

tf = mmt['tfidf']
assert tf.token_pattern == r'[^\s.,]+' and tf.sublinear_tf and tf.norm == 'l2' and tf.lowercase and tf.ngram_range == (1, 1)
assert not mmt['pca_img'].whiten and not mmt['pca_txt'].whiten
voc = tf.vocabulary_
npz = {'pca_img_mean': mmt['pca_img'].mean_, 'pca_img_comp': mmt['pca_img'].components_,
       'pca_txt_mean': mmt['pca_txt'].mean_, 'pca_txt_comp': mmt['pca_txt'].components_,
       'svd_comp': mmt['svd'].components_, 'tfidf_vocab': np.array(sorted(voc, key=voc.get)), 'tfidf_idf': tf.idf_}
for c in ['Category', 'Subcategory', 'Concept']:
    npz[f'prompt_{c}_names'] = np.array(mmt['prompt_names'][c])
    npz[f'prompt_{c}_emb'] = np.asarray(mmt['prompt_emb'][c], dtype=np.float32)
np.savez(OUT / 'transforms.npz', **npz)
print({k: v.shape for k, v in npz.items()})
""")

md("## 3. Tabel train, user, dan postingan test")
code(r"""
data.loc[IS_TR, ['Uid', 'Category', 'Subcategory', 'Concept', 'fold', 'label']].reset_index(drop=True) \
    .to_parquet(OUT / 'train_rows.parquet', index=False)

meta = pd.read_parquet(SAMPLE_DIR / 'metadata.parquet',
                       columns=['Pid', 'Title', 'Alltags', 'photo_firstdatetaken', 'img_reencoded'])
meta['Pid'] = meta['Pid'].astype(str)
meta = meta.set_index('Pid')
d = data.join(meta, on='Pid')
assert d['img_reencoded'].notna().all(), 'metadata.parquet tidak memuat semua Pid base.parquet'

PROFILE = ['photo_count', 'ispro', 'photo_firstdatetaken', 'has_user_desc', 'user_desc_len', 'has_loc_desc',
           'has_pathalias', 'tz_offset_h', 'has_timezone']
ACT = ['user_prev_posts', 'user_posts_prev_24h', 'days_since_prev', 'user_same_text_prev']

uh = art['uh_user_stats'].rename(columns=lambda c: f'uh_{c}')
users = d.sort_values('post_ts', kind='stable').groupby('Uid').tail(1).set_index('Uid')[PROFILE + ACT]   # baris terakhir apa adanya
users = users.join(uh, how='left')
users['uh_count'] = users['uh_count'].fillna(0).astype(int)
users['n_train_posts'] = d.loc[IS_TR].groupby('Uid').size().reindex(users.index).fillna(0).astype(int)
users['n_posts'] = d.groupby('Uid').size().reindex(users.index).astype(int)
users.to_parquet(OUT / 'users.parquet')

te = d.loc[~IS_TR].set_index('Pid')
test_posts = te[['Uid', 'post_ts', 'Title', 'Alltags', 'Category', 'Subcategory', 'Concept', 'is_video',
                 'lat', 'lon', 'geoacc', 'label'] + PROFILE + ACT].copy()
fin = pd.read_parquet(PRED_DIR / 'final_test.parquet').set_index('Pid')
test_posts['pred_final'] = fin.loc[test_posts.index, 'pred'].values
for n in names:
    _, p = load_preds(n)
    test_posts[f'pred_{n}'] = pd.Series(p, index=PID_TE).loc[test_posts.index].values
test_posts['user_lama'] = test_posts['Uid'].isin(set(d.loc[IS_TR, 'Uid']))
print('users:', users.shape, '| test_posts:', test_posts.shape)
""")

md("## 4. Foto test & sampel uji kesamaan (parity)")
code(r"""
rng = np.random.default_rng(SEED)
photo_pids = rng.choice(np.asarray(PID_TE), N_PHOTOS, replace=False)
zf = zipfile.ZipFile(SAMPLE_DIR / 'images.zip')
for i, p in enumerate(photo_pids):
    (OUT / 'photos' / f'{p}.jpg').write_bytes(zf.read(f'images/{p}.jpg'))
    if i % 500 == 0:
        print(f'  foto {i}/{N_PHOTOS}', flush=True)
test_posts['has_photo'] = test_posts.index.isin(set(photo_pids))
test_posts.to_parquet(OUT / 'test_posts.parquet')

cand = [p for p in photo_pids if not bool(meta.loc[p, 'img_reencoded'])]
par_pids = set(rng.choice(np.asarray(cand), N_PARITY, replace=False))
parts = []
for k in range(N_FOLDS):
    X = get_split(k, ALL)['test'][0]
    X = X.assign(Pid=data.loc[X.index, 'Pid'].values, fold=k)
    parts.append(X[X['Pid'].isin(par_pids)])
parity = pd.concat(parts, ignore_index=True)[['Pid', 'fold'] + ALL]
parity.to_parquet(OUT / 'parity.parquet', index=False)
print('foto:', len(photo_pids), '| parity:', parity.shape)
""")

md("## 5. Validasi & simpan")
code(r"""
# (a) model teks = model pickle (pada fitur parity)
for k in range(N_FOLDS):
    Xk = parity.loc[parity.fold == k, feature_names]
    b = lgb.Booster(model_file=str(OUT / f'lgbm_fold{k}.txt'))
    diff = np.abs(b.predict(Xk) - skl_models[k].predict(Xk)).max()
    assert diff < 1e-9, f'fold {k}: model teks ≠ pickle ({diff})'
# (b) rata-rata 5 model teks pada seluruh test = prediksi test LightGBM notebook 06
tp = np.mean([lgb.Booster(model_file=str(OUT / f'lgbm_fold{k}.txt')).predict(get_split(k, ALL)['test'][0])
              for k in range(N_FOLDS)], axis=0)
_, ref = load_preds('lightgbm')
assert np.abs(tp - ref).max() < 1e-6, f'prediksi test berbeda ({np.abs(tp - ref).max()})'
# (c) kelengkapan
assert len(list((OUT / 'photos').glob('*.jpg'))) == N_PHOTOS
assert len(parity) == N_PARITY * N_FOLDS and parity['Pid'].isin(set(photo_pids)).all()
print('validasi OK: model teks identik, prediksi test LightGBM identik, foto & parity lengkap')

for f in ['02_scenario_preprocessing', '04_ablation', '05_imbalance', '06_models', '07_ensemble']:
    shutil.copy2(REPORT_DIR / f'{f}.csv', OUT / 'reports' / f'{f}.csv')
shutil.make_archive(str(ZIP_PATH.with_suffix('')), 'zip', OUT)
print(f'tersimpan: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.0f} MB)')
""")

md(r"""
## 6. Langkah berikutnya

1. Download `MyDrive/SEM7/fp-datmin-50k/app_bundle.zip`.
2. Ekstrak isinya ke folder `app/bundle/` di repo (sehingga ada `app/bundle/features.json`, `app/bundle/photos/`, …).
3. Ikuti `app/README.md`.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                                                'language_info': {'name': 'python'}, 'colab': {'provenance': []}})
nbf.write(nb, Path(sys.argv[1]) / 'notebooks' / '08_app_bundle.ipynb'); print('wrote 08')
