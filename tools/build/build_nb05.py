"""Builds notebooks/05_scenario_imbalance.ipynb."""
import sys
from pathlib import Path
import nbformat as nbf
sys.path.insert(0, str(Path(__file__).parent))
from nbcommon import SETUP, LOAD, LGB, STALE

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 05 — Skenario 1: Penanganan Data Tidak Seimbang (Imbalanced Regression)

**Penanggung jawab:** Anggota 3 · **Runtime Colab:** CPU (High-RAM disarankan) · ±30–45 menit ·
**Butuh:** hasil notebook 02 & 03. *Run all*, izinkan akses Google Drive. Kalau terputus, *Run all* lagi: varian yang
sudah selesai dimuat dari cache.

**Masalah:** label padat di skor 5–10, sedangkan postingan sangat sepi (≤ P10) dan sangat populer (≥ P90) jarang.
Model cenderung "main aman" dan menebak ke tengah, sehingga error di kedua ujung besar (paper HyperFusion juga
mencatat prediksi yang konservatif di skor ekstrem).

**Model tetap:** LightGBM Huber dengan semua fitur, parameter & fold sama. Yang berubah **hanya perlakuan data latih**.
Resampling/pembobotan **hanya dilakukan pada fold latih**; validasi dan test tidak disentuh.

| Varian | Cara kerja |
|---|---|
| **Tanpa** | baseline |
| **LDS (reweighting)** | Label Distribution Smoothing (Yang dkk., 2021): kepadatan label dihaluskan dengan kernel Gaussian, bobot sampel = (1/kepadatan)^0,5, dinormalisasi rata-rata 1 |
| **Oversampling biner** | baris di wilayah langka (≤ P10 atau ≥ P90 fold latih) diduplikasi sehingga tiap ujung jadi 2× |
| **SMOGN** | data sintetis untuk wilayah langka: interpolasi dengan tetangga terdekat (SMOTER) bila dekat, noise Gaussian bila jauh (Branco dkk., 2017). Tetangga dicari di ruang PCA 32-d, karena SMOGN asli tidak sanggup di ±250 dimensi × 32 ribu baris |

Metrik utama skenario ini: **MAE bawah** (label ≤ P10) dan **MAE atas** (label ≥ P90), dengan SRC dan MAE keseluruhan
sebagai pengecek "harga" yang dibayar.
""")
md("## 0. Konfigurasi & data")
code("NB_NAME = '05_imbalance'\n" + SETUP.strip())
code(LOAD.strip())
code(LGB.strip())

md("## 1. Distribusi label & wilayah langka")
code(r"""
lo, hi = np.percentile(Y_TR, [10, 90])
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.hist(Y_TR, bins=80, color='tab:gray')
ax.axvspan(Y_TR.min(), lo, color='tab:red', alpha=0.15, label=f'langka bawah (≤ {lo:.2f})')
ax.axvspan(hi, Y_TR.max(), color='tab:blue', alpha=0.15, label=f'langka atas (≥ {hi:.2f})')
ax.set_xlabel('label'); ax.legend(); ax.set_title('1. Distribusi label train & wilayah langka'); savefig('label_rare'); plt.show()
""")

md("## 2. Fungsi perlakuan data latih")
code(r"""
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

def lds_weights(y, bins=100, sigma=2.0, power=0.5):
    hist, edges = np.histogram(y, bins=bins)
    dens = gaussian_filter1d(hist.astype(float), sigma) + 1e-6
    b = np.clip(np.digitize(y, edges[1:-1]), 0, bins - 1)
    w = (1.0 / dens[b]) ** power
    return w / w.mean()

def rare_regions(y):
    lo, hi = np.percentile(y, [10, 90])
    return [np.where(y <= lo)[0], np.where(y >= hi)[0]]

def prep_none(X, y, k):
    return X, y, None

def prep_lds(X, y, k):
    return X, y, lds_weights(y)

def prep_oversample(X, y, k):
    idx = np.concatenate([np.arange(len(y))] + rare_regions(y))
    return X.iloc[idx].reset_index(drop=True), y[idx], None

def prep_smogn(X, y, k, ratio=1.0, n_neighbors=5, pert=0.02, seed=SEED):
    rng = np.random.default_rng(seed + k)
    num = [c for c in X.columns if c not in CAT_COLS]
    Z = X[num].to_numpy(dtype=float)
    med, sd = np.nanmedian(Z, 0), np.nanstd(Z, 0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1
    Zs = (np.where(np.isnan(Z), med, Z) - med) / sd
    emb = PCA(32, random_state=seed).fit_transform(Zs)
    syn_X, syn_y, seed_rows = [], [], []
    for region in rare_regions(y):                    # wilayah bawah & atas diproses terpisah
        nn = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(emb[region])
        dist, nb = nn.kneighbors(emb[region])
        thr = np.median(dist[:, 1:]) / 2              # aturan SMOGN: tetangga "aman" kalau cukup dekat
        s = rng.integers(0, len(region), int(len(region) * ratio))
        j = rng.integers(1, n_neighbors + 1, len(s))
        a, b = region[s], region[nb[s, j]]
        close = dist[s, j] < thr
        t = rng.random(len(s))[:, None]
        xa, xb = Z[a], Z[b]
        interp = np.where(np.isnan(xa) | np.isnan(xb), xa, xa + t * (xb - xa))      # SMOTER
        noise = xa + rng.normal(0, pert, xa.shape) * sd                              # noise Gaussian
        syn_X.append(np.where(close[:, None], interp, noise))
        syn_y.append(np.where(close, y[a] + t[:, 0] * (y[b] - y[a]), y[a] + rng.normal(0, pert, len(s)) * y.std()))
        seed_rows.append(a)
    syn = pd.DataFrame(np.vstack(syn_X), columns=num)
    for i, c in enumerate(num):                       # kolom biner tetap biner, kolom bilangan bulat tetap bulat
        v = Z[:, i][~np.isnan(Z[:, i])]
        if len(v) and np.isin(v, [0, 1]).all():
            syn[c] = np.where(syn[c].isna(), np.nan, (syn[c] >= 0.5).astype(float))
        elif len(v) and (v == np.round(v)).all():
            syn[c] = syn[c].round()
    for c in CAT_COLS:                                # kategori disalin dari baris benih
        syn[c] = X[c].iloc[np.concatenate(seed_rows)].values
    X_new = pd.concat([X.reset_index(drop=True), syn[X.columns]], ignore_index=True)
    for c in CAT_COLS:
        X_new[c] = pd.Categorical(X_new[c], categories=X[c].cat.categories)
    return X_new, np.concatenate([y] + syn_y), None

# cek cepat pada fold 0
s0 = get_split(0, ALL)['train']
for name, f in [('LDS', prep_lds), ('oversampling', prep_oversample), ('SMOGN', prep_smogn)]:
    Xn, yn, w = f(s0[0], s0[1], 0)
    print(f'{name:13s}: {len(s0[1]):6d} → {len(yn):6d} baris | bobot min/maks: '
          f'{"-" if w is None else f"{w.min():.2f}/{w.max():.2f}"}')
""")

md(r"""
### 2.1 Visualisasi perlakuan pada fold 0

Kiri: bobot LDS terhadap label. Kanan: distribusi label sebelum & sesudah SMOGN.
""")
code(r"""
yn_smogn = prep_smogn(s0[0], s0[1], 0)[1]
fig, axes = plt.subplots(1, 2, figsize=(15, 3.8))
o = np.argsort(s0[1]); axes[0].plot(s0[1][o], lds_weights(s0[1])[o]); axes[0].set_xlabel('label'); axes[0].set_ylabel('bobot')
axes[0].set_title('2.1 Bobot sampel LDS')
axes[1].hist(s0[1], bins=80, alpha=0.6, label='asli'); axes[1].hist(yn_smogn, bins=80, alpha=0.5, label='+ SMOGN')
axes[1].legend(); axes[1].set_xlabel('label'); axes[1].set_title('2.1 Distribusi label fold latih 0')
plt.tight_layout(); savefig('treatments'); plt.show()
""")

md("## 3. Menjalankan semua varian")
code(r"""
VARIANTS = {'tanpa': prep_none, 'LDS': prep_lds, 'oversampling biner': prep_oversample, 'SMOGN': prep_smogn}
RERUN = False
CACHE = REPORT_DIR / '05_imbalance_results.pkl'
results = pickle.load(open(CACHE, 'rb')) if CACHE.exists() and not RERUN else {}
for name, f in VARIANTS.items():
    if name in results:
        print(f'{name:20s} (dari cache)'); continue
    t0 = time.time(); print(name)
    results[name] = run_lgb_cv(ALL, prepare=f)
    pickle.dump({k: {kk: vv for kk, vv in v.items() if kk != 'models'} for k, v in results.items()}, open(CACHE, 'wb'))
    print(f'    → test {metrics(Y_TE, results[name]["test_pred"])}  ({time.time() - t0:.0f} s)\n', flush=True)
""")

md("## 4. Hasil")
code(r"""
rows = {}
for name, r in results.items():
    fm = pd.DataFrame(r['fold_metrics'])
    row = {f'CV {c}': fm[c].mean() for c in ['SRC', 'MAE', 'MAE bawah', 'MAE atas']}
    row.update({f'test {k}': v for k, v in metrics(Y_TE, r['test_pred']).items()})
    row.update(bootstrap_ci(Y_TE, r['test_pred']))
    rows[name] = row
tab = pd.DataFrame(rows).T.infer_objects()
tab.to_csv(REPORT_DIR / '05_imbalance.csv')
num = [c for c in tab.columns if 'CI' not in c]
display(tab.style.format({c: '{:.4f}' for c in num})
        .background_gradient(subset=['test SRC'], cmap='Greens')
        .background_gradient(subset=['test MAE', 'test MAE bawah', 'test MAE atas'], cmap='Reds_r'))

print('Selisih terhadap "tanpa" di test (bootstrap berpasangan, CI 95%):')
display(pd.DataFrame({n: paired_delta(Y_TE, results[n]['test_pred'], results['tanpa']['test_pred'])
                      for n in results if n != 'tanpa'}).T)
""")
code(r"""
bins = np.quantile(Y_TE, np.linspace(0, 1, 11)); bins[-1] += 1e-9
b = np.digitize(Y_TE, bins[1:-1])
fig, axes = plt.subplots(1, 2, figsize=(17, 4.5))
for name, r in results.items():
    e = pd.Series(np.abs(Y_TE - r['test_pred'])).groupby(b).mean()
    axes[0].plot(e.index, e.values, 'o-', label=name)
    bias = pd.Series(r['test_pred'] - Y_TE).groupby(b).mean()
    axes[1].plot(bias.index, bias.values, 'o-', label=name)
axes[0].set_xlabel('desil label test (0 = paling sepi)'); axes[0].set_ylabel('MAE'); axes[0].legend(); axes[0].set_title('4. MAE per desil label')
axes[1].axhline(0, color='k', lw=0.8); axes[1].set_xlabel('desil label test'); axes[1].set_ylabel('rata-rata (prediksi − label)')
axes[1].set_title('4. Bias per desil (positif = terlalu tinggi)'); axes[1].legend()
plt.tight_layout(); savefig('error_by_decile'); plt.show()

fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.5), sharex=True, sharey=True)
for ax, (name, r) in zip(axes, results.items()):
    ax.hexbin(Y_TE, r['test_pred'], gridsize=45, cmap='viridis', mincnt=1, bins='log')
    ax.plot([0, 16], [0, 16], 'r--', lw=1); ax.set_title(name); ax.set_xlabel('label')
axes[0].set_ylabel('prediksi'); plt.suptitle('4. Prediksi vs label (test)'); plt.tight_layout(); savefig('pred_vs_label'); plt.show()
""")

md(r"""
## 5. Rekomendasi

Varian yang dipakai seterusnya dipilih begini: kalau sebuah varian **menurunkan MAE ujung** tanpa membuat SRC turun
signifikan (CI ΔSRC memuat 0 atau positif), varian itu direkomendasikan untuk model akhir; kalau tidak, tetap "tanpa".
""")
code(r"""
base_src = metrics(Y_TE, results['tanpa']['test_pred'])['SRC']
cand = []
for n in results:
    if n == 'tanpa': continue
    d = paired_delta(Y_TE, results[n]['test_pred'], results['tanpa']['test_pred'])
    m = metrics(Y_TE, results[n]['test_pred']); m0 = metrics(Y_TE, results['tanpa']['test_pred'])
    gain_ext = (m0['MAE bawah'] + m0['MAE atas']) - (m['MAE bawah'] + m['MAE atas'])
    if d['ΔSRC 95% CI'][1] >= 0 and gain_ext > 0:
        cand.append((gain_ext, n))
best = max(cand)[1] if cand else 'tanpa'
print('rekomendasi:', best)
json.dump({'recommended': best}, open(REPORT_DIR / '05_imbalance_choice.json', 'w'))
for n, r in results.items():
    save_preds(f'lgbm_imb_{re.sub(r"[^a-z]+", "_", n.lower()).strip("_")}', r)
""")
md(r"""
## 6. Ringkasan

""" + STALE + r"""LightGBM tetap (257 fitur, parameter sama). Perlakuan hanya pada fold latih; validasi dan test tidak diubah.

| Varian | CV SRC | test SRC | ΔSRC vs tanpa [CI 95%] | test MAE | MAE bawah | MAE atas |
|---|---|---|---|---|---|---|
| **tanpa** | **0,7428** | **0,7354** | – | **1,210** | 1,844 | 1,635 |
| LDS (bobot sampel) | 0,7386 | 0,7306 | −0,0049 [−0,0065; −0,0035] | 1,223 | 1,797 | **1,523** |
| oversampling biner | 0,7379 | 0,7314 | −0,0041 [−0,0053; −0,0028] | 1,218 | **1,760** | 1,573 |
| SMOGN | 0,7402 | 0,7322 | −0,0033 [−0,0045; −0,0022] | 1,218 | 1,805 | 1,591 |

**Kesimpulan:**
1. **Ketiga perlakuan memang menurunkan error di ujung distribusi.** LDS paling baik untuk postingan sangat populer
   (MAE atas 1,635 → 1,523, −7%), oversampling biner paling baik untuk postingan paling sepi (MAE bawah 1,844 → 1,760, −5%).
2. **Harganya: performa keseluruhan turun secara signifikan.** Semua varian menurunkan test SRC 0,003–0,005 (CI tidak
   memuat nol) dan menaikkan MAE keseluruhan 0,008–0,013, karena model jadi kurang tepat untuk 80% postingan di tengah.
   Hasil CV menunjukkan pola yang sama.
3. **Rekomendasi untuk model akhir: tanpa perlakuan** (dipilih otomatis berdasarkan CV SRC). Kalau aplikasi lebih
   mementingkan deteksi postingan viral daripada peringkat keseluruhan, LDS adalah pilihan terbaik.
4. Prediksi tetap konservatif di kedua ujung (lihat grafik error per desil). Perlakuan imbalance hanya mengurangi gejala
   ini sedikit; penyebab utamanya adalah informasi yang memang tidak tersedia (mis. jumlah follower).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                                                'language_info': {'name': 'python'}, 'colab': {'provenance': []}})
nbf.write(nb, Path(sys.argv[1]) / 'notebooks' / '05_scenario_imbalance.ipynb'); print('wrote 05')
