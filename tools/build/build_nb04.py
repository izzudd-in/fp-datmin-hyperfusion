"""Builds notebooks/04_ablation_modality.ipynb."""
import sys
from pathlib import Path
import nbformat as nbf
sys.path.insert(0, str(Path(__file__).parent))
from nbcommon import SETUP, LOAD, LGB, STALE

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 04 — Skenario Ablasi Modalitas

**Penanggung jawab:** Anggota 2 · **Runtime Colab:** CPU (disarankan **High-RAM**, lebih banyak core) · ±30–45 menit ·
**Butuh:** hasil notebook 02 & 03. *Run all*, izinkan akses Google Drive. Kalau terputus, *Run all* lagi: varian yang
sudah selesai dimuat dari cache.

**Pertanyaan:** seberapa besar sumbangan tiap modalitas (metadata, gambar, teks, kemiripan gambar–teks) terhadap
prediksi popularitas? Dibandingkan dengan tabel ablasi paper HyperFusion.

**Model tetap:** LightGBM, Huber loss, parameter sama untuk semua varian, fold 5 blok waktu yang sama dengan notebook
lain. Yang berubah **hanya kelompok fitur**.

| Kelompok | Isi |
|---|---|
| **Metadata (M)** | waktu, profil & riwayat aktivitas user, riwayat popularitas user (target encoding), kategori, lokasi |
| **Visual (V)** | CLIP gambar (PCA 64) + ukuran/rasio/format foto |
| **Teks (T)** | CLIP teks (PCA 64) + TF-IDF→SVD 64 + statistik teks (jumlah tag, panjang judul, ...) |
| **Cross-modal (X)** | kemiripan gambar–teks, gambar–Concept, gambar–Subcategory, teks–Concept, peringkat zero-shot |

**Varian:**
1. *Bertahap*: M → M+V → M+V+T → M+V+T+X (= semua)
2. *Tanpa satu kelompok* (seperti paper): semua − V, semua − T, semua − M, semua − geo, semua − riwayat user
""")
md("## 0. Konfigurasi & data")
code("NB_NAME = '04_ablation'\n" + SETUP.strip())
code(LOAD.strip())
code(LGB.strip())

md("## 1. Menjalankan semua varian")
code(r"""
geo_free = [c for c in ALL if c not in GEO]
user_free = [c for c in ALL if c not in USER_HIST]
VARIANTS = {
    'M':                     META,
    'M + V':                 META + VISUAL,
    'M + V + T':             META + VISUAL + TEXT,
    'M + V + T + X (semua)': ALL,
    'semua − visual':        [c for c in ALL if c not in VISUAL],
    'semua − teks':          [c for c in ALL if c not in TEXT],
    'semua − metadata':      VISUAL + TEXT + CROSS,
    'semua − geo':           geo_free,
    'semua − riwayat user':  user_free,
}
RERUN = False      # True = hitung ulang semua varian meskipun hasil sebelumnya tersimpan
CACHE = REPORT_DIR / '04_ablation_results.pkl'
results = pickle.load(open(CACHE, 'rb')) if CACHE.exists() and not RERUN else {}
for name, cols in VARIANTS.items():
    if name in results:
        print(f'{name:24s} (dari cache)'); continue
    t0 = time.time(); print(f'{name}  [{len(cols)} fitur]')
    results[name] = run_lgb_cv(cols, keep_models=(name == 'M + V + T + X (semua)'))
    results[name]['n_feat'] = len(cols)
    # cache (model hanya disimpan untuk varian lengkap, dipakai SHAP di bagian 3)
    pickle.dump({k: v if k == 'M + V + T + X (semua)' else {kk: vv for kk, vv in v.items() if kk != 'models'}
                 for k, v in results.items()}, open(CACHE, 'wb'))
    print(f'    → CV SRC {np.mean([m["SRC"] for m in results[name]["fold_metrics"]]):.4f} | '
          f'test SRC {metrics(Y_TE, results[name]["test_pred"])["SRC"]:.4f}  ({time.time() - t0:.0f} s)\n', flush=True)
""")

md("## 2. Hasil")
code(r"""
tab = pd.DataFrame({k: {**summarize(v), 'jumlah fitur': v['n_feat']} for k, v in results.items()}).T.infer_objects()
full = tab.loc['M + V + T + X (semua)']
tab['Δ test SRC vs semua'] = tab['test SRC'] - full['test SRC']
tab['Δ test MAE vs semua'] = tab['test MAE'] - full['test MAE']
tab.to_csv(REPORT_DIR / '04_ablation.csv')
num = [c for c in tab.columns if 'CI' not in c]
display(tab.style.format({c: '{:.4f}' for c in num if c != 'jumlah fitur'} | {'jumlah fitur': '{:.0f}'})
        .background_gradient(subset=['test SRC'], cmap='Greens').background_gradient(subset=['test MAE'], cmap='Reds_r'))
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(17, 5))
inc = tab.loc[['M', 'M + V', 'M + V + T', 'M + V + T + X (semua)']]
x = np.arange(len(inc))
axes[0].plot(x, inc['CV SRC'], 'o-', label='CV (mean 5 fold)'); axes[0].plot(x, inc['test SRC'], 's-', label='test')
for i, v in enumerate(inc['test SRC']):
    axes[0].annotate(f'{v:.3f}', (i, v), textcoords='offset points', xytext=(0, -15), ha='center', fontsize=9)
axes[0].set_xticks(x, inc.index, rotation=10); axes[0].set_ylabel('SRC'); axes[0].legend(); axes[0].set_title('2. Penambahan modalitas bertahap')
abl = tab.loc[[i for i in tab.index if i.startswith('semua −')], 'Δ test SRC vs semua'].sort_values()
abl.plot.barh(ax=axes[1], color='tab:red'); axes[1].axvline(0, color='k', lw=0.8)
axes[1].set_xlabel('Δ test SRC dibanding model lengkap (negatif = modalitas itu penting)'); axes[1].set_title('2. Menghapus satu kelompok')
plt.tight_layout(); savefig('ablation'); plt.show()
""")

md(r"""
### 2.1 Pembanding: tabel ablasi paper HyperFusion

Paper memakai data penuh SMP 2025, fitur follower/views, 4 model + ensemble + pseudo-label. Yang dibandingkan
adalah **arah dan urutan** penurunan, bukan angka mutlaknya.
""")
code(r"""
paper = pd.DataFrame({'paper SRC': [0.7324, 0.6916, 0.7196, 0.7068, 0.7294]},
                     index=['M + V + T + X (semua)', 'semua − visual', 'semua − teks', 'semua − metadata', 'semua − geo'])
paper['paper Δ SRC'] = paper['paper SRC'] - 0.7324
cmp = paper.join(tab[['test SRC', 'Δ test SRC vs semua']].rename(columns={'test SRC': 'kita SRC', 'Δ test SRC vs semua': 'kita Δ SRC'}))
display(cmp.round(4))
""")

md(r"""
## 3. Feature importance model lengkap

Kontribusi tiap fitur dihitung dengan **SHAP (TreeSHAP bawaan LightGBM, `pred_contrib`)** pada data test, lalu
dijumlahkan per kelompok modalitas.
""")
code(r"""
models = results['M + V + T + X (semua)']['models']
Xt = get_split('full', ALL)['test'][0]
rng = np.random.default_rng(SEED); sub = rng.choice(len(Xt), min(3000, len(Xt)), replace=False)
contrib = np.mean([m.booster_.predict(Xt.iloc[sub], pred_contrib=True)[:, :-1] for m in models], axis=0)
shap_abs = pd.Series(np.abs(contrib).mean(0), index=ALL).sort_values(ascending=False)
group = {}
for g, cols in [('metadata: riwayat user', USER_HIST), ('metadata: lokasi', GEO), ('visual', VISUAL), ('teks', TEXT), ('cross-modal', CROSS)]:
    for c in cols: group.setdefault(c, g)
for c in ALL: group.setdefault(c, 'metadata: lainnya')
by_group = shap_abs.groupby(shap_abs.index.map(group)).sum().sort_values()

fig, axes = plt.subplots(1, 2, figsize=(18, 7), gridspec_kw={'width_ratios': [1, 1.3]})
(by_group / by_group.sum()).plot.barh(ax=axes[0], color='tab:blue'); axes[0].set_xlabel('proporsi |SHAP|')
axes[0].set_title('3. Kontribusi per kelompok modalitas')
top = shap_abs.head(25).sort_values()
top.plot.barh(ax=axes[1], color=[sns.color_palette('tab10')[['metadata: riwayat user', 'metadata: lokasi', 'visual', 'teks', 'cross-modal', 'metadata: lainnya'].index(group[c])] for c in top.index])
axes[1].set_xlabel('rata-rata |SHAP|'); axes[1].set_title('3. 25 fitur terpenting (warna = kelompok)')
plt.tight_layout(); savefig('shap'); plt.show()
""")
md(r"""
### 3.1 Untuk siapa modalitas konten paling membantu? (user lama vs user baru)
""")
code(r"""
seen = data.loc[~IS_TR, 'Uid'].isin(set(data.loc[IS_TR, 'Uid'])).values
rows = {}
for name in ['M', 'M + V', 'M + V + T', 'M + V + T + X (semua)']:
    p = results[name]['test_pred']
    rows[name] = {'SRC user lama': metrics(Y_TE[seen], p[seen])['SRC'], 'SRC user baru': metrics(Y_TE[~seen], p[~seen])['SRC'],
                  'MAE user lama': metrics(Y_TE[seen], p[seen])['MAE'], 'MAE user baru': metrics(Y_TE[~seen], p[~seen])['MAE']}
display(pd.DataFrame(rows).T.round(4))
save_preds('lgbm_all_ablation', results['M + V + T + X (semua)'])
""")

md(r"""
## 4. Ringkasan

""" + STALE + r"""**Penambahan bertahap (test SRC / MAE)**

| Fitur | Jumlah fitur | CV SRC | test SRC [CI 95%] | test MAE |
|---|---|---|---|---|
| M (metadata) | 48 | 0,659 | 0,6767 [0,663; 0,688] | 1,305 |
| M + V (+ visual) | 117 | 0,684 | 0,7017 [0,689; 0,712] | 1,271 |
| M + V + T (+ teks) | 251 | 0,742 | 0,7361 [0,725; 0,747] | 1,208 |
| M + V + T + X (+ cross-modal, **semua**) | 257 | 0,743 | 0,7354 [0,724; 0,746] | 1,210 |

**Dibuang satu per satu dari "semua" (Δ test SRC), dibanding ablasi paper**

| Kelompok dibuang | Kita | Paper |
|---|---|---|
| metadata | **−0,124** | −0,026 |
| riwayat user (bagian dari metadata) | −0,079 | – |
| teks | −0,028 | −0,013 |
| visual | −0,006 | **−0,041** |
| geo | −0,002 | −0,003 |

**Kesimpulan:**
1. **Semua modalitas menyumbang.** Visual menambah +0,025 SRC di atas metadata, teks menambah +0,034 lagi. Cross-modal
   (cosine similarity gambar–teks) tidak menambah apa-apa (−0,0007, jauh di dalam CI), dan geo hampir nol (hanya 11%
   postingan punya geotag).
2. **Urutan kepentingan berbeda dengan paper.** Di kita: metadata > teks > visual > geo; di paper: visual > metadata >
   teks > geo. Dua penyebab: (a) metadata kita memuat riwayat popularitas user (target encoding + `uh_*`) yang sangat
   kuat, dan paper tidak melaporkan ablasi riwayat user secara terpisah; (b) embedding teks dan gambar CLIP berada di
   ruang yang sama, sehingga saat visual dibuang informasinya sebagian besar sudah terwakili oleh teks (sendirian
   visual tetap menambah +0,025, tetapi nyaris redundan setelah ada teks).
3. **SHAP** (model "semua"): proporsi |SHAP| teks 37%, riwayat user 25%, metadata lainnya 23%, visual 12%, cross-modal
   2%, lokasi 1,5%. Fitur teratas: `n_tags`, `concept_freq`, `uh_recent5`, `user_te_mean`, Subcategory.
4. **Fitur konten paling membantu user baru.** Dari M ke M + V + T, SRC user baru naik 0,532 → 0,636 (+0,10),
   sedangkan user lama hanya 0,848 → 0,858 (+0,01). Untuk user lama, riwayatnya sendiri sudah sangat informatif;
   untuk user baru, isi postingan (gambar & teks) satu-satunya petunjuk.
5. Model "semua" (257 fitur) tetap dipakai di notebook 05–07. Selisihnya dengan M + V + T tidak bermakna, dan
   memakai semua fitur membuat skenario lain tetap sebanding dengan ablasi ini.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                                                'language_info': {'name': 'python'}, 'colab': {'provenance': []}})
nbf.write(nb, Path(sys.argv[1]) / 'notebooks' / '04_ablation_modality.ipynb'); print('wrote 04')
