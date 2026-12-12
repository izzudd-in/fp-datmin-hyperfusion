"""Builds notebooks/07_ensemble_analysis.ipynb."""
import sys
from pathlib import Path
import nbformat as nbf
sys.path.insert(0, str(Path(__file__).parent))
from nbcommon import SETUP, LOAD, STALE

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 07 — Skenario 3 (wajib): Ensemble Learning + Analisis Hasil

**Penanggung jawab:** Anggota 5 · **Runtime Colab:** CPU · ±5–10 menit · **Butuh:** hasil notebook 02, 03, dan 06

*Run all*, izinkan akses Google Drive.

Bahan: prediksi **OOF** (out-of-fold) dan prediksi **test** dari 6 model notebook 06. Karena OOF dibuat dengan fold
yang sama, ensemble bisa dilatih di OOF tanpa kebocoran.

| Varian | Cara kerja |
|---|---|
| **Single terbaik** | model tunggal dengan CV SRC tertinggi |
| **Rata-rata sederhana** | rata-rata semua model |
| **Weighted average** | bobot ≥ 0, jumlah 1, dioptimasi meminimalkan MAE di OOF (seperti paper) |
| **Stacking 2 level** | meta-model **Ridge / ElasticNet / LightGBM** dengan input prediksi OOF |
| **Context-aware stacking** | meta-model LightGBM dengan input prediksi OOF **+ konteks** (kategori, riwayat user, kemiripan gambar–teks, jumlah tag). Ide: bobot model yang terbaik bisa berbeda untuk user lama vs baru, atau per kategori |

**Evaluasi jujur (nested):** untuk skor CV, ensemble untuk fold *k* dilatih di OOF fold lain lalu diuji di fold *k*.
Ensemble akhir dilatih di seluruh OOF, lalu dipakai pada prediksi test. **Pemilihan metode akhir berdasarkan CV**,
bukan test, supaya test tetap menjadi penilaian yang bersih.
""")
md("## 0. Konfigurasi & data")
code("NB_NAME = '07_ensemble'\n" + SETUP.strip())
code(LOAD.strip())
code(r"""
import lightgbm as lgb
from scipy.optimize import minimize
from sklearn.linear_model import Ridge, ElasticNet

names = json.load(open(REPORT_DIR / '06_models_list.json'))['models']
P_oof, P_te = {}, {}
for n in names:
    P_oof[n], P_te[n] = load_preds(n)
P_oof, P_te = pd.DataFrame(P_oof), pd.DataFrame(P_te)
FOLD_TR = FOLD[IS_TR]
base_rows = {n: {'CV SRC': np.mean([metrics(Y_TR[FOLD_TR == k], P_oof[n].values[FOLD_TR == k])['SRC'] for k in range(N_FOLDS)]),
                 'test SRC': metrics(Y_TE, P_te[n])['SRC'], 'test MAE': metrics(Y_TE, P_te[n])['MAE']} for n in names}
display(pd.DataFrame(base_rows).T.sort_values('CV SRC', ascending=False).round(4))
""")

md("## 1. Varian ensemble")
code(r"""
def nested(fit_pred, X, Xt):
    # X, Xt: DataFrame input meta-model (OOF train, test). Mengembalikan OOF ensemble (nested) & prediksi test.
    oof = np.zeros(len(Y_TR))
    for k in range(N_FOLDS):
        tr, va = FOLD_TR != k, FOLD_TR == k
        oof[va] = fit_pred(X[tr], Y_TR[tr], X[va])[0]
    pt, info = fit_pred(X, Y_TR, Xt)
    return {'oof': oof, 'test_pred': pt, 'info': info,
            'fold_metrics': [metrics(Y_TR[FOLD_TR == k], oof[FOLD_TR == k]) for k in range(N_FOLDS)]}

def fp_single(X, y, Xa):
    cv = {c: stats.spearmanr(y, X[c])[0] for c in X.columns}
    best = max(cv, key=cv.get)
    return Xa[best].values, {'model': best}

def fp_mean(X, y, Xa):
    return Xa.mean(1).values, {'weights': {c: 1 / X.shape[1] for c in X.columns}}

def fp_weighted(X, y, Xa):
    A = X.values; n = A.shape[1]
    obj = lambda w: np.abs(A @ w - y).mean()
    r = minimize(obj, np.full(n, 1 / n), method='SLSQP', bounds=[(0, 1)] * n,
                 constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1})
    w = np.clip(r.x, 0, None); w /= w.sum()
    return Xa.values @ w, {'weights': dict(zip(X.columns, w.round(4)))}

def fp_sklearn(make):
    def f(X, y, Xa):
        m = make().fit(X.values, y)
        return m.predict(Xa.values), {'coef': dict(zip(X.columns, np.round(m.coef_, 4))), 'intercept': float(m.intercept_), 'model': m}
    return f

META_LGB = dict(objective='huber', alpha=1.0, learning_rate=0.03, n_estimators=400, num_leaves=7, min_child_samples=200,
                feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, random_state=SEED, verbose=-1)
def fp_lgb(X, y, Xa):
    m = lgb.LGBMRegressor(**META_LGB).fit(X, y)
    return m.predict(Xa), {'model': m}

# Konteks untuk context-aware stacking. Untuk baris OOF fold k, fitur target-encoding diambil dari peran 'val' model k
# (sama persis dengan yang "dilihat" model dasar saat memprediksi baris itu); untuk test dari peran 'test' model 'full'.
CTX = ['Category_cat', 'user_te_count', 'user_te_std', 'user_prev_posts_log', 'has_prev_post', 'sim_img_txt', 'n_tags', 'has_geo']
CTX += ['uh_count_log', 'uh_gap_log']                                          # riwayat user 305k
ctx_tr = pd.concat([get_split(k, CTX)['val'][0] for k in range(N_FOLDS)])
ctx_tr = ctx_tr.loc[data.index[IS_TR]]                       # urutkan sesuai urutan baris train
ctx_te = get_split('full', CTX)['test'][0]
X_ctx_tr = pd.concat([P_oof.reset_index(drop=True), ctx_tr.reset_index(drop=True)], axis=1)
X_ctx_te = pd.concat([P_te.reset_index(drop=True), ctx_te.reset_index(drop=True)], axis=1)

ENS = {}
t0 = time.time()
ENS['single terbaik'] = nested(fp_single, P_oof, P_te)
ENS['rata-rata sederhana'] = nested(fp_mean, P_oof, P_te)
ENS['weighted average'] = nested(fp_weighted, P_oof, P_te)
ENS['stacking Ridge'] = nested(fp_sklearn(lambda: Ridge(alpha=1.0)), P_oof, P_te)
ENS['stacking ElasticNet'] = nested(fp_sklearn(lambda: ElasticNet(alpha=1e-3, l1_ratio=0.5, max_iter=10_000)), P_oof, P_te)
ENS['stacking LightGBM'] = nested(fp_lgb, P_oof, P_te)
ENS['context-aware stacking'] = nested(fp_lgb, X_ctx_tr, X_ctx_te)
print(f'selesai ({time.time() - t0:.0f} s)')
print('model tunggal terbaik:', ENS['single terbaik']['info']['model'])
print('bobot weighted average:', ENS['weighted average']['info']['weights'])
print('koefisien Ridge:', ENS['stacking Ridge']['info']['coef'])
""")

md("## 2. Hasil skenario ensemble")
code(r"""
best_single = ENS['single terbaik']['test_pred']
rows = {}
for n, r in ENS.items():
    fm = pd.DataFrame(r['fold_metrics'])
    row = {'CV SRC': fm['SRC'].mean(), 'CV SRC std': fm['SRC'].std(), 'CV MAE': fm['MAE'].mean()}
    row.update({f'test {k}': v for k, v in metrics(Y_TE, r['test_pred']).items()})
    row.update(bootstrap_ci(Y_TE, r['test_pred']))
    if n != 'single terbaik':
        d = paired_delta(Y_TE, r['test_pred'], best_single)
        row.update({'ΔSRC vs single': d['ΔSRC'], 'ΔSRC 95% CI': d['ΔSRC 95% CI'], 'ΔMAE vs single': d['ΔMAE'], 'ΔMAE 95% CI': d['ΔMAE 95% CI']})
    rows[n] = row
tab = pd.DataFrame(rows).T.infer_objects()
tab.to_csv(REPORT_DIR / '07_ensemble.csv')
num = [c for c in tab.columns if 'CI' not in c]
display(tab.style.format({c: '{:.4f}' for c in num}, na_rep='-').background_gradient(subset=['test SRC'], cmap='Greens')
        .background_gradient(subset=['test MAE'], cmap='Reds_r'))

FINAL = tab['CV SRC'].idxmax()
print(f'Metode akhir (dipilih berdasarkan CV SRC): {FINAL}')
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(18, 4.8))
order = tab.sort_values('CV SRC').index
y = np.arange(len(order))
axes[0].barh(y - 0.2, tab.loc[order, 'CV SRC'], 0.4, label='CV'); axes[0].barh(y + 0.2, tab.loc[order, 'test SRC'], 0.4, label='test')
axes[0].set_yticks(y, order); axes[0].set_xlim(tab[['CV SRC', 'test SRC']].min().min() - 0.02, None); axes[0].legend()
axes[0].set_title('2. SRC tiap metode ensemble')
w = pd.Series(ENS['weighted average']['info']['weights']).sort_values()
w.plot.barh(ax=axes[1], color='tab:green'); axes[1].set_title('2. Bobot weighted average (dioptimasi di OOF)')
plt.tight_layout(); savefig('ensemble_comparison'); plt.show()
""")

md(r"""
## 3. Perbandingan dengan paper HyperFusion

Angka paper berasal dari data penuh SMP 2025 (±305 ribu latih), memakai fitur follower/views (tidak tersedia di
dataset HF), dan evaluasi di test resmi. Kita memakai sampel 50 ribu dan holdout temporal 10 ribu. Jadi yang dibandingkan
adalah **arah**, bukan angka mutlak.
""")
code(r"""
best_m = metrics(Y_TE, ENS[FINAL]['test_pred'])
cmp = pd.DataFrame({'SRC': [0.7324, 0.7253, best_m['SRC'], metrics(Y_TE, best_single)['SRC']],
                    'MAE': [1.2402, 1.2631, best_m['MAE'], metrics(Y_TE, best_single)['MAE']]},
                   index=['paper: HyperFusion lengkap', 'paper: tanpa ensemble', f'kita: {FINAL}', 'kita: single terbaik'])
display(cmp.round(4))
""")

md("## 4. Analisis hasil model akhir")
code(r"""
pred = ENS[FINAL]['test_pred']; te = data.loc[~IS_TR].reset_index(drop=True)
te['pred'] = pred; te['err'] = pred - te['label']; te['abs_err'] = te['err'].abs()
te['user lama'] = te['Uid'].isin(set(data.loc[IS_TR, 'Uid']))
fig, axes = plt.subplots(2, 2, figsize=(17, 10))

ax = axes[0, 0]
ax.hexbin(te['label'], te['pred'], gridsize=50, cmap='viridis', mincnt=1, bins='log'); ax.plot([0, 16], [0, 16], 'r--', lw=1)
pb = pd.qcut(te['pred'], 10, duplicates='drop'); cal = te.groupby(pb, observed=True)[['pred', 'label']].mean()
ax.plot(cal['label'], cal['pred'], 'wo-', ms=5, label='rata-rata per desil prediksi'); ax.legend()
ax.set_xlabel('label'); ax.set_ylabel('prediksi'); ax.set_title(f'4a. Prediksi vs label (SRC {best_m["SRC"]:.3f})')

ax = axes[0, 1]
d = pd.qcut(te['label'], 10, labels=False)
g = te.groupby(d).agg(MAE=('abs_err', 'mean'), bias=('err', 'mean'))
ax.bar(g.index - 0.2, g['MAE'], 0.4, label='MAE'); ax.bar(g.index + 0.2, g['bias'], 0.4, label='bias (pred − label)')
ax.axhline(0, color='k', lw=0.8); ax.set_xlabel('desil label (0 = paling sepi)'); ax.legend()
ax.set_title('4b. Error per desil label → prediksi konservatif di kedua ujung')

ax = axes[1, 0]
cat = te.groupby('Category').apply(lambda g: pd.Series({'SRC': stats.spearmanr(g['label'], g['pred'])[0], 'MAE': g['abs_err'].mean(), 'n': len(g)}))
cat = cat.sort_values('SRC')
ax.barh(cat.index, cat['SRC'], color='tab:blue'); ax.set_xlabel('SRC')
for i, (s, n) in enumerate(zip(cat['SRC'], cat['n'])): ax.text(s, i, f' n={int(n)}', va='center', fontsize=8)
ax.set_title('4c. SRC per kategori')

ax = axes[1, 1]
hb = pd.cut(te['user_prev_posts_log'].fillna(0), [-0.01, 0, np.log1p(5), np.log1p(50), np.log1p(500), 99],
            labels=['0', '1–5', '6–50', '51–500', '>500'])
u = te.groupby([hb, 'user lama'], observed=True).apply(lambda g: stats.spearmanr(g['label'], g['pred'])[0]).unstack()
u.plot.bar(ax=ax, rot=0); ax.set_xlabel('jumlah postingan user sebelumnya (seluruh Flickr dataset)'); ax.set_ylabel('SRC')
ax.set_title('4d. SRC menurut riwayat user'); ax.legend(title='user ada di train')
plt.tight_layout(); savefig('final_analysis'); plt.show()

print(f'std prediksi / std label = {pred.std() / te["label"].std():.3f} (< 1 berarti prediksi tertarik ke tengah)')
display(te.groupby('user lama').apply(lambda g: pd.Series(metrics(g['label'], g['pred']) | {'n': len(g)})).round(4))
""")
md(r"""
### 4.1 Contoh prediksi paling meleset

Atas: prediksi **terlalu rendah** (postingan ternyata populer). Bawah: prediksi **terlalu tinggi**. Gambar dibaca
langsung dari `images.zip`.
""")
code(r"""
from PIL import Image
zf = zipfile.ZipFile(SAMPLE_DIR / 'images.zip') if (SAMPLE_DIR / 'images.zip').exists() else None
def load_img(pid):
    p = SAMPLE_DIR / 'images' / f'{pid}.jpg'
    if p.exists(): return Image.open(p)
    if zf is not None: return Image.open(io.BytesIO(zf.read(f'images/{pid}.jpg')))
    return None
fig, axes = plt.subplots(2, 6, figsize=(21, 8))
for r, idx in enumerate([te.nsmallest(6, 'err').index, te.nlargest(6, 'err').index]):
    for c, i in enumerate(idx):
        ax = axes[r, c]; img = load_img(te.at[i, 'Pid']); ax.axis('off')
        if img is not None: ax.imshow(img)
        ax.set_title(f'label {te.at[i, "label"]:.1f} | pred {te.at[i, "pred"]:.1f}\n{te.at[i, "Category"][:22]}\n'
                     f'{str(te.at[i, "title_clean"])[:28]}', fontsize=8)
axes[0, 0].text(-0.1, 0.5, 'terlalu rendah', transform=axes[0, 0].transAxes, rotation=90, va='center', ha='right', fontsize=12)
axes[1, 0].text(-0.1, 0.5, 'terlalu tinggi', transform=axes[1, 0].transAxes, rotation=90, va='center', ha='right', fontsize=12)
plt.suptitle('4.1 Kesalahan terbesar model akhir', fontsize=13); plt.tight_layout(); savefig('worst_errors'); plt.show()
""")

md("## 5. Simpan model akhir (untuk Streamlit & laporan)")
code(r"""
final = {'method': FINAL, 'base_models': names, 'info': {k: v for k, v in ENS[FINAL]['info'].items()},
         'context_cols': CTX if FINAL == 'context-aware stacking' else [],
         'test_metrics': best_m, 'label_train': np.sort(Y_TR).astype(np.float32)}   # label train untuk persentil di Streamlit
pickle.dump(final, open(MODEL_DIR / 'final_ensemble.pkl', 'wb'))
pd.DataFrame({'Pid': PID_TE, 'label': Y_TE, 'pred': ENS[FINAL]['test_pred']}).to_parquet(PRED_DIR / 'final_test.parquet', index=False)
print('tersimpan:', MODEL_DIR / 'final_ensemble.pkl', '|', PRED_DIR / 'final_test.parquet')
""")
md(r"""
## 6. Ringkasan & kesimpulan

""" + STALE + r"""**Perbandingan metode ensemble** (6 base model dari notebook 06, fold sama; ΔSRC/ΔMAE vs single terbaik dengan bootstrap
berpasangan)

| Metode | CV SRC | test SRC [CI 95%] | test MAE | ΔSRC [CI 95%] | ΔMAE [CI 95%] |
|---|---|---|---|---|---|
| single terbaik (LightGBM) | 0,7412 | 0,7354 [0,724; 0,746] | 1,2103 | – | – |
| rata-rata sederhana | 0,7538 | 0,7438 [0,733; 0,754] | 1,2000 | +0,0084 [0,006; 0,011] | −0,010 [−0,016; −0,005] |
| weighted average | 0,7554 | **0,7445** [0,733; 0,755] | **1,1961** | +0,0091 [0,007; 0,011] | −0,014 [−0,019; −0,009] |
| stacking Ridge | 0,7560 | 0,7443 [0,733; 0,755] | 1,2065 | +0,0089 [0,007; 0,011] | −0,004 [−0,009; 0,001] |
| **stacking ElasticNet (akhir)** | **0,7560** | 0,7443 [0,733; 0,755] | 1,2065 | +0,0089 [0,007; 0,011] | −0,004 [−0,009; 0,001] |
| stacking LightGBM | 0,7520 | 0,7435 [0,732; 0,754] | 1,2063 | +0,0081 [0,006; 0,010] | −0,004 [−0,010; 0,001] |
| context-aware stacking | 0,7481 | 0,7435 [0,732; 0,754] | 1,2051 | +0,0081 [0,006; 0,010] | −0,005 [−0,011; 0,000] |

**Perbandingan dengan paper HyperFusion**

| | SRC | MAE |
|---|---|---|
| paper: HyperFusion lengkap | 0,7324 | 1,2402 |
| paper: tanpa ensemble | 0,7253 | 1,2631 |
| **kita: stacking ElasticNet** | **0,7443** | **1,2065** |
| kita: single terbaik (LightGBM) | 0,7354 | 1,2103 |

**Kesimpulan:**
1. **Semua metode ensemble lebih baik dari model tunggal secara signifikan**: ΔSRC +0,008 s.d. +0,009, dan CI tidak
   memuat nol. Metode akhir dipilih berdasarkan CV SRC (bukan test): **stacking ElasticNet**, test SRC 0,7443 dan
   MAE 1,2065. Weighted average memberi MAE test sedikit lebih kecil (1,1961), tetapi memilih metode berdasarkan test
   berarti "mengintip" data uji, jadi pilihan tetap mengikuti CV. Bedanya pun di dalam CI.
2. **Bobot ensemble menunjukkan nilai keragaman.** Weighted average memberi bobot terbesar ke MLP co-attention (0,29)
   dan LightGBM (0,27), lalu XGBoost 0,16, CatBoost 0,14, TabNet 0,12, FT-Transformer 0,03. MLP mendapat bobot
   terbesar meskipun bukan model tunggal terbaik, karena kesalahannya paling berbeda dari model boosting.
3. **Context-aware stacking tidak menambah apa-apa** dibanding stacking linear: informasi kategori dan riwayat user
   sudah dipakai oleh base model, sehingga meta-model tidak mendapat petunjuk baru.
4. **Dibanding paper**: hasil akhir kita (SRC 0,7443, MAE 1,2065) **di atas** HyperFusion (0,7324; 1,2402), dan
   peningkatan dari ensemble serupa (+0,009 vs +0,007 di paper). **Catatan penting:** protokolnya tidak identik. Paper
   diuji pada test set resmi SMP Challenge dengan seluruh data latih, sedangkan kita memakai holdout temporal 10.000
   postingan terbaru dari sampel 50.000. Jadi angka ini menunjukkan pipeline kita setara atau lebih baik *pada protokol
   evaluasi kita*, bukan peringkat di leaderboard resmi.
5. **Kelompok yang paling sulit diprediksi:**
   - **User baru** (59,5% postingan test): SRC 0,650, MAE 1,415, sedangkan user lama SRC 0,860, MAE 0,900. User yang
     sama sekali tidak punya riwayat di seluruh dataset hanya SRC ±0,59.
   - **Skor ekstrem**: prediksi konservatif (std prediksi = 0,857 × std label). Desil paling sepi diprediksi terlalu
     tinggi (bias ±+1,7) dan desil paling populer terlalu rendah (bias ±−1,2); MAE bawah 1,75, MAE atas 1,57.
   - **Kategori**: terbaik Urban (0,87), Family (0,85), Fashion & Electronics (0,82); tersulit Holiday&Celebrations
     (0,61), Entertainment (0,63), Travel&Active&Sports (0,66). Holiday juga kategori yang paling bergeser musiman
     (20% postingan train → 11% test), dan popularitas konten acara sangat bergantung pada momen.

**Keterbatasan**
- Tidak ada data follower, following, dan views user (padahal termasuk 5 fitur teratas paper); diganti riwayat
  popularitas user yang dihitung kausal dan fold-safe.
- Hanya sampel 50.000 dari 305.613 postingan berlabel (1/6) karena keterbatasan waktu & komputasi.
- Tanpa pseudo-labeling (butuh ekstraksi CLIP 180 ribu foto test; di paper hanya +0,004 SRC).
- Protokol evaluasi berbeda dengan paper (lihat poin 4).

**Saran pengembangan**: pseudo-labeling pada data test tak berlabel, sampel lebih besar (100 ribu / data penuh),
tuning hyperparameter base model, fine-tuning CLIP, dan varian LDS (notebook 05) bila fokusnya mendeteksi postingan viral.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                                                'language_info': {'name': 'python'}, 'colab': {'provenance': []}})
nbf.write(nb, Path(sys.argv[1]) / 'notebooks' / '07_ensemble_analysis.ipynb'); print('wrote 07')
