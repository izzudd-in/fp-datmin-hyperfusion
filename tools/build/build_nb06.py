"""Builds notebooks/06_scenario_models.ipynb."""
import sys
from pathlib import Path
import nbformat as nbf
sys.path.insert(0, str(Path(__file__).parent))
from nbcommon import SETUP, LOAD, LGB, STALE

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 06 — Skenario 2: Perbandingan Model

**Penanggung jawab:** Anggota 4 · **Runtime Colab:** **GPU** (T4, **High-RAM** disarankan: lebih banyak core CPU untuk
LightGBM/CatBoost) · ±4–5 jam · **Butuh:** hasil notebook 02 & 03 (dan 04 untuk baris pembanding "parameter default")

*Run all*, izinkan akses Google Drive, lalu biarkan tab tetap terbuka. Kalau runtime terputus, *Run all* lagi: model
yang sudah selesai dimuat dari cache dan tuning Optuna melanjutkan percobaan terakhir.

Enam model dilatih dengan **fitur, fold (5 blok waktu), dan loss yang sama (Huber, δ = 1)**, sesuai paper
HyperFusion yang memakai Huber loss di semua base model.

| Model | Jenis | Input | Catatan |
|---|---|---|---|
| **LightGBM** | gradient boosting (leaf-wise) | semua fitur tabular (±250) | kategori native; **hyperparameter di-tuning (Optuna)** |
| **CatBoost** | gradient boosting (simetris) | sama | model utama paper; kategori native |
| **XGBoost** | gradient boosting (level-wise) | sama | pseudo-Huber |
| **TabNet** | deep learning tabular (attentive feature selection) | fitur tabular ter-skala + embedding kategori | model paper |
| **MLP co-attention** | deep learning multimodal | embedding CLIP gambar + teks penuh (768-d) + metadata | co-attention gambar↔teks↔metadata, head FC + BatchNorm + ReLU (gabungan "MLP co-attention" & "CLIP hierarchical predictor" di paper) |
| **FT-Transformer** | transformer tabular (Gorishniy dkk., 2021) | fitur tabular ter-skala | tiap fitur jadi token |

Untuk model neural: imputasi median + `QuantileTransformer` (normal) **di-fit di fold latih saja**; kolom biner
dibiarkan apa adanya. Semua model memakai early stopping pada fold validasi (MAE). Model neural dilatih dengan
**3 seed per fold** lalu prediksinya dirata-rata: hasil model neural sangat bergantung pada inisialisasi acak, dan
rata-rata beberapa seed mengurangi variansi itu (CV lebih stabil, prediksi test lebih baik).

**Output** (dipakai notebook 07 untuk ensemble): prediksi OOF train & prediksi test per model di `preds/`, dan model
per fold di `models/06/` (untuk Streamlit).
""")
md("## 0. Konfigurasi & data")
code(r"""
import sys, subprocess, importlib
for pkg, pip_name in [('catboost', 'catboost'), ('xgboost', 'xgboost'), ('pytorch_tabnet', 'pytorch-tabnet'), ('optuna', 'optuna')]:
    try:
        importlib.import_module(pkg)
    except ImportError:
        print('install', pip_name); subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pip_name], check=True)
""")
code("NB_NAME = '06_models'\n" + SETUP.strip() + r"""

QUICK = False       # True = uji cepat (tanpa tuning, iterasi & epoch sangat dikurangi; hasil TIDAK representatif)
RERUN = []          # nama model yang ingin dilatih ulang walaupun hasilnya sudah tersimpan, mis. ['catboost']
TUNE_TRIALS = 40    # jumlah percobaan Optuna untuk LightGBM (0 = tanpa tuning)
FINAL_LR = 0.02     # learning rate LightGBM akhir (tuning memakai 0,05 supaya cepat)
NN_SEEDS = 3        # model neural: jumlah seed per fold yang prediksinya dirata-rata
""")
code(LOAD.strip())
code(LGB.strip() + r"""

import torch, torch.nn as nn
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '(tanpa GPU: model neural akan lambat)')
M6_DIR = MODEL_DIR / '06'; M6_DIR.mkdir(parents=True, exist_ok=True)
POS = np.full(len(data), -1); POS[np.where(IS_TR)[0]] = np.arange(IS_TR.sum())
SPLITS = {k: get_split(k, ALL) for k in range(N_FOLDS)}     # matriks tiap fold, dipakai ulang semua model

clip = np.load(FEAT_DIR / 'clip_embeddings.npz', allow_pickle=True)
assert (clip['pid'] == data['Pid'].astype(str).values).all()
IMG, TXT = clip['img'].astype(np.float32), clip['txt'].astype(np.float32)
print('CLIP:', IMG.shape, TXT.shape)
""")

md(r"""
## 1. Kerangka CV bersama

`run_cv` menjalankan 5 fold untuk satu model, menyimpan prediksi OOF/test, dan mencatat waktu latih. Hasil tiap model
disimpan begitu selesai, jadi kalau runtime terputus cukup **Run all** lagi: model yang sudah selesai dilewati.
""")
code(r"""
CACHE = REPORT_DIR / '06_models_results.pkl'
results = pickle.load(open(CACHE, 'rb')) if CACHE.exists() else {}

def run_cv(name, fit_fold):
    if name in results and name not in RERUN:
        print(f'{name}: sudah ada (dari cache)'); return results[name]
    oof = np.zeros(IS_TR.sum()); tp = np.zeros((~IS_TR).sum()); fm = []; t0 = time.time()
    print(name)
    for k in range(N_FOLDS):
        tk = time.time()
        pv, pt, vidx = fit_fold(k)
        oof[POS[vidx]] = pv; tp += pt / N_FOLDS
        fm.append(metrics(data['label'].values[vidx], pv))
        print(f'    fold {k}: SRC {fm[-1]["SRC"]:.4f}  MAE {fm[-1]["MAE"]:.4f}  ({time.time() - tk:.0f} s)', flush=True)
    res = {'oof': oof, 'test_pred': tp, 'fold_metrics': fm, 'time_s': time.time() - t0}
    results[name] = res; pickle.dump(results, open(CACHE, 'wb')); save_preds(name, res)
    print(f'    → CV SRC {np.mean([m["SRC"] for m in fm]):.4f} | test SRC {metrics(Y_TE, tp)["SRC"]:.4f} | '
          f'test MAE {metrics(Y_TE, tp)["MAE"]:.4f}  ({res["time_s"] / 60:.1f} menit)\n', flush=True)
    return res

def n_iter(full, quick):
    return quick if QUICK else full
""")

md("## 2. Model berbasis pohon (gradient boosting)")
md(r"""
### 2.1 LightGBM + tuning hyperparameter (Optuna)

LightGBM adalah model tunggal terbaik di run sebelumnya, jadi hyperparameter-nya dicari dengan **Optuna**
(TPE sampler):
- **Objektif:** rata-rata SRC validasi pada 5 fold blok waktu yang sama. **Test tidak dipakai sama sekali.**
- Percobaan pertama = parameter default (yang dipakai notebook 04/05), jadi hasil tuning tidak mungkin lebih buruk di CV.
- Selama pencarian learning rate 0,05 (cepat). Model akhir memakai parameter terbaik dengan learning rate 0,02
  (`FINAL_LR`); learning rate lebih kecil + early stopping umumnya sedikit lebih akurat.
- Percobaan yang jelas lebih buruk dari median dihentikan setelah fold ke-2 (*MedianPruner*) untuk menghemat waktu.
- Setiap percobaan disimpan ke `reports/06_optuna_lgb.db` di Drive. Kalau runtime terputus, pencarian dilanjutkan.

CatBoost, XGBoost, dan model neural memakai parameter tetap (satu kali CV CatBoost ±12 menit, terlalu mahal untuk
puluhan percobaan). Ini dicatat sebagai keterbatasan perbandingan: LightGBM mendapat "bantuan" tuning.
""")
code(r"""
import optuna, shutil
optuna.logging.set_verbosity(optuna.logging.WARNING)
LGB_SEARCH = {**LGB_PARAMS, 'learning_rate': 0.05}
DEFAULT_TRIAL = {'num_leaves': LGB_PARAMS['num_leaves'], 'min_child_samples': LGB_PARAMS['min_child_samples'],
                 'feature_fraction': LGB_PARAMS['feature_fraction'], 'bagging_fraction': LGB_PARAMS['bagging_fraction'],
                 'lambda_l1': 1e-3, 'lambda_l2': LGB_PARAMS['lambda_l2'], 'max_bin': 255}

def lgb_cv_src(params, trial=None):
    scores = []
    for k in range(N_FOLDS):
        s = SPLITS[k]
        m = lgb.LGBMRegressor(**params)
        m.fit(s['train'][0], s['train'][1], eval_set=[(s['val'][0], s['val'][1])],
              callbacks=[lgb.early_stopping(200, first_metric_only=True, verbose=False)])
        scores.append(stats.spearmanr(s['val'][1], m.predict(s['val'][0]))[0])
        if trial is not None:
            trial.report(float(np.mean(scores)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(scores))

def objective(trial):
    p = {**LGB_SEARCH,
         'num_leaves': trial.suggest_int('num_leaves', 15, 255, log=True),
         'min_child_samples': trial.suggest_int('min_child_samples', 10, 300, log=True),
         'feature_fraction': trial.suggest_float('feature_fraction', 0.15, 0.9),
         'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
         'lambda_l1': trial.suggest_float('lambda_l1', 1e-3, 10, log=True),
         'lambda_l2': trial.suggest_float('lambda_l2', 1e-3, 50, log=True),
         'max_bin': trial.suggest_categorical('max_bin', [63, 127, 255])}
    return lgb_cv_src(p, trial)

DB_DRIVE = REPORT_DIR / '06_optuna_lgb.db'
DB_LOCAL = Path('/content/06_optuna_lgb.db') if IN_COLAB else DB_DRIVE     # SQLite di disk lokal, salinan di Drive
if DB_LOCAL != DB_DRIVE and DB_DRIVE.exists() and not DB_LOCAL.exists():
    shutil.copy(DB_DRIVE, DB_LOCAL)
study = optuna.create_study(study_name='lightgbm', storage=f'sqlite:///{DB_LOCAL.as_posix()}', load_if_exists=True,
                            direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10),
                            pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
if not study.trials:
    study.enqueue_trial(DEFAULT_TRIAL)

def after_trial(st, t):
    if DB_LOCAL != DB_DRIVE:
        shutil.copy(DB_LOCAL, DB_DRIVE)
    v = 'dihentikan (pruned)' if t.state == optuna.trial.TrialState.PRUNED else f'{t.value:.4f}'
    print(f'  percobaan {t.number:3d}: CV SRC {v} | terbaik {st.best_value:.4f}', flush=True)

n_done = sum(t.state.is_finished() for t in study.trials)
if not QUICK and TUNE_TRIALS > n_done:
    print(f'tuning: {n_done} percobaan sudah ada, lanjut {TUNE_TRIALS - n_done} lagi')
    t0 = time.time()
    study.optimize(objective, n_trials=TUNE_TRIALS - n_done, callbacks=[after_trial])
    print(f'selesai ({(time.time() - t0) / 60:.0f} menit)')

done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
LGB_TUNED = {**LGB_SEARCH, **(study.best_params if done and not QUICK else {}), 'learning_rate': FINAL_LR}
json.dump(LGB_TUNED, open(REPORT_DIR / '06_lgb_best_params.json', 'w'), indent=1, default=str)
if done:
    print(f'CV SRC parameter default: {done[0].value:.4f} → terbaik: {study.best_value:.4f} '
          f'(percobaan {study.best_trial.number}; {len(done)} selesai, '
          f'{sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)} dihentikan)')
    display(pd.DataFrame({'default': DEFAULT_TRIAL, 'terbaik': study.best_params}))
    v = pd.Series([t.value for t in done], index=[t.number for t in done])
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(v.index, v.values, 'o', alpha=0.6, label='percobaan selesai')
    ax.step(v.index, v.cummax().values, 'r-', where='post', label='terbaik sejauh ini')
    ax.axhline(done[0].value, color='gray', ls='--', lw=1, label='parameter default')
    ax.set_xlabel('percobaan ke-'); ax.set_ylabel('CV SRC (lr 0,05)'); ax.legend(); ax.set_title('2.1 Riwayat tuning Optuna LightGBM')
    savefig('optuna_history'); plt.show()
""")
md("Model LightGBM akhir: parameter terbaik + learning rate `FINAL_LR`, early stopping 200 iterasi.")
code(r"""
def fit_lgb(k):
    s = SPLITS[k]
    m = lgb.LGBMRegressor(**{**LGB_TUNED, 'n_estimators': n_iter(20000, 100)})
    m.fit(s['train'][0], s['train'][1], eval_set=[(s['val'][0], s['val'][1])],
          callbacks=[lgb.early_stopping(200, first_metric_only=True, verbose=False)])
    print(f'      fold {k}: {m.best_iteration_} iterasi')
    pickle.dump(m, open(M6_DIR / f'lightgbm_fold{k}.pkl', 'wb'))
    return m.predict(s['val'][0]), m.predict(s['test'][0]), s['val'][2]
run_cv('lightgbm', fit_lgb);
""")
md(r"""
### 2.2 CatBoost

`Huber:delta=1.0`, kedalaman 6, early stopping 200 iterasi, **CPU**.

Dua hal yang berbeda dari LightGBM/XGBoost:
- **Target di-center** (dikurangi rata-rata label fold latih, lalu ditambahkan kembali lewat bias model). Untuk loss
  Huber, CatBoost tidak memulai dari rata-rata label (tidak ada `boost_from_average`) tetapi dari 0. Karena label
  ±6,4 jauh di atas δ = 1, langkah awalnya tidak stabil. Pada run pertama di GPU, MAE per fold melonjak sampai 8,4 dan
  SRC CV hanya 0,49. XGBoost di bawah memakai `base_score` = rata-rata untuk alasan yang sama.
- **CPU, bukan GPU:** Huber di GPU CatBoost tidak stabil pada run pertama, dan GPU juga tidak lebih cepat di sini
  (metrik MAE tetap dihitung di CPU).
""")
code(r"""
from catboost import CatBoostRegressor, Pool

def to_cb(X):
    X = X.copy()
    for c in CAT_COLS:
        X[c] = X[c].astype(str)
    return X

CB_PARAMS = dict(loss_function='Huber:delta=1.0', eval_metric='MAE', learning_rate=0.06, depth=6, l2_leaf_reg=3,
                 random_seed=SEED, od_type='Iter', od_wait=200, verbose=0, allow_writing_files=False,
                 task_type='CPU', thread_count=-1)
def fit_cb(k):
    s = SPLITS[k]
    mu = float(np.mean(s['train'][1]))                       # center target (lihat penjelasan di atas)
    tr = Pool(to_cb(s['train'][0]), s['train'][1] - mu, cat_features=CAT_COLS)
    va = Pool(to_cb(s['val'][0]), s['val'][1] - mu, cat_features=CAT_COLS)
    m = CatBoostRegressor(iterations=n_iter(5000, 100), **CB_PARAMS)
    m.fit(tr, eval_set=va, use_best_model=True)
    sc, b = m.get_scale_and_bias(); m.set_scale_and_bias(sc, b + mu)   # mu masuk ke model → predict() sudah skala asli
    print(f'      fold {k}: {m.get_best_iteration()} iterasi')
    m.save_model(str(M6_DIR / f'catboost_fold{k}.cbm'))
    return m.predict(va), m.predict(Pool(to_cb(s['test'][0]), cat_features=CAT_COLS)), s['val'][2]
run_cv('catboost', fit_cb);
""")
md("### 2.3 XGBoost")
code(r"""
import xgboost as xgb
XGB_PARAMS = dict(objective='reg:pseudohubererror', huber_slope=1.0, eval_metric='mae', learning_rate=0.05, max_depth=7,
                  min_child_weight=5, subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0, tree_method='hist',
                  enable_categorical=True, max_cat_to_onehot=1, early_stopping_rounds=200, random_state=SEED,
                  device='cuda' if DEVICE == 'cuda' else 'cpu')
def fit_xgb(k):
    s = SPLITS[k]
    m = xgb.XGBRegressor(n_estimators=n_iter(5000, 100), base_score=float(np.mean(s['train'][1])), **XGB_PARAMS)
    m.fit(s['train'][0], s['train'][1], eval_set=[(s['val'][0], s['val'][1])], verbose=False)
    m.save_model(str(M6_DIR / f'xgboost_fold{k}.json'))
    return m.predict(s['val'][0]), m.predict(s['test'][0]), s['val'][2]
run_cv('xgboost', fit_xgb);
""")

md(r"""
## 3. Model neural

### 3.1 Persiapan input (di-fit per fold latih)
""")
code(r"""
from sklearn.preprocessing import QuantileTransformer

NUM_NN = [c for c in ALL if c not in CAT_COLS]
CAT_DIMS = [len(data[c].cat.categories) + 1 for c in CAT_COLS]          # +1 = kategori tak dikenal
CLIP_PCA = set(mcfg['img_pca_cols'] + mcfg['txt_pca_cols'])
COATT_IDX = [i for i, c in enumerate(NUM_NN) if c not in CLIP_PCA]       # MLP co-attention memakai CLIP penuh

def neural_split(k):
    s = SPLITS[k]
    Xa = s['train'][0][NUM_NN]
    med = Xa.median()
    binary = [c for c in NUM_NN if Xa[c].dropna().isin([0, 1]).all()]
    cont = [c for c in NUM_NN if c not in binary]
    qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=200_000, random_state=SEED)
    qt.fit(Xa[cont].fillna(med[cont]))
    out = {}
    for role, (X, y, idx) in s.items():
        Xn = X[NUM_NN].fillna(med).copy()
        Xn[cont] = qt.transform(Xn[cont])
        out[role] = {'num': Xn.values.astype(np.float32),
                     'cat': np.stack([X[c].cat.codes.values + 1 for c in CAT_COLS], 1).astype(np.int64),
                     'img': IMG[idx], 'txt': TXT[idx], 'y': y.astype(np.float32), 'idx': idx}
    return out, {'median': med, 'qt': qt, 'cont': cont, 'num_cols': NUM_NN}

D0, _ = neural_split(0)
print({r: {kk: v.shape for kk, v in d.items() if kk != 'idx'} for r, d in D0.items()})
print('cek skala (train fold 0): mean', D0['train']['num'].mean().round(3), '| std', D0['train']['num'].std().round(3))
del D0
""")
md(r"""
### 3.2 Loop latih bersama (PyTorch)

AdamW, Huber loss (δ = 1), mixed precision di GPU, `ReduceLROnPlateau`, early stopping pada MAE validasi
(bobot terbaik dikembalikan). Bias output diinisialisasi ke rata-rata label supaya awal latihan stabil.
`fit_nn_seeds` melatih `NN_SEEDS` model per fold (seed berbeda = inisialisasi & urutan batch berbeda) lalu merata-rata
prediksinya.
""")
code(r"""
def to_t(d, i=None):
    sl = slice(None) if i is None else i
    return {k: torch.from_numpy(v[sl]).to(DEVICE) for k, v in d.items() if k not in ('y', 'idx')}

@torch.no_grad()
def predict_nn(model, d, bs=2048):
    model.eval(); out = []
    for i in range(0, len(d['y']), bs):
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            out.append(model(to_t(d, slice(i, i + bs))).float().cpu().numpy())
    return np.concatenate(out)

def train_nn(make, D, epochs, lr, bs, patience, wd=1e-5, seed=SEED, tag=''):
    torch.manual_seed(seed)
    model = make().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, patience // 3))
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == 'cuda')
    loss_fn = nn.HuberLoss(delta=1.0)
    tr, n = D['train'], len(D['train']['y'])
    y_t = torch.from_numpy(tr['y']).to(DEVICE)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train(); perm = np.random.default_rng(seed * 1000 + ep).permutation(n)
        for i in range(0, n - bs + 1 if n >= bs else 1, bs):          # batch terakhir yang kecil dibuang (BatchNorm)
            b = perm[i:i + bs]
            with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
                loss = loss_fn(model(to_t(tr, b)).float(), y_t[b])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
        mae = np.abs(predict_nn(model, D['val']) - D['val']['y']).mean()
        sched.step(mae)
        if mae < best - 1e-4:
            best, bad = mae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    print(f'      {tag} epoch terbaik MAE val {best:.4f} (berhenti di epoch {ep + 1})')
    return model

def fit_nn_seeds(name, k, make, **kw):
    # make(y0) → model baru. Rata-rata prediksi NN_SEEDS model; semua bobot disimpan dalam satu file per fold.
    D, prep = neural_split(k)
    y0, ns = float(D['train']['y'].mean()), n_iter(NN_SEEDS, 1)
    pv, pt, states = 0, 0, []
    for sd in range(ns):
        m = train_nn(lambda: make(y0), D, seed=SEED + sd, tag=f'fold {k} seed {sd}:', **kw)
        pv = pv + predict_nn(m, D['val']) / ns
        pt = pt + predict_nn(m, D['test']) / ns
        states.append({kk: v.cpu() for kk, v in m.state_dict().items()})
    torch.save({'states': states, 'prep': prep}, M6_DIR / f'{name}_fold{k}.pt')
    return pv, pt, D['val']['idx']
""")
md(r"""
### 3.3 MLP dengan co-attention (multimodal)

Empat token berdimensi 256: **gambar** (CLIP), **teks** (CLIP), **metadata** (MLP dari fitur tabular),
**kategori** (embedding). Token gambar dan teks masing-masing melakukan *attention* ke keempat token (co-attention),
lalu digabung dengan interaksi gambar×teks dan diteruskan ke head **FC → BatchNorm → ReLU** bertingkat.
""")
code(r"""
class CoAttnMLP(nn.Module):
    def __init__(self, n_num, cat_dims, emb_dim, d=256, heads=4, drop=0.2, y0=6.4):
        super().__init__()
        self.num = nn.Sequential(nn.Linear(n_num, d), nn.BatchNorm1d(d), nn.ReLU(), nn.Dropout(drop), nn.Linear(d, d))
        self.cat = nn.ModuleList([nn.Embedding(n, 16) for n in cat_dims])
        self.cat_proj = nn.Linear(16 * len(cat_dims), d)
        self.img = nn.Sequential(nn.Dropout(0.1), nn.Linear(emb_dim, d), nn.LayerNorm(d))
        self.txt = nn.Sequential(nn.Dropout(0.1), nn.Linear(emb_dim, d), nn.LayerNorm(d))
        self.att_i = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.att_t = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.norm_i, self.norm_t = nn.LayerNorm(d), nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(5 * d, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(drop / 2), nn.Linear(128, 1))
        nn.init.constant_(self.head[-1].bias, y0)
    def forward(self, b):
        m = self.num(b['num'][:, COATT_IDX])
        c = self.cat_proj(torch.cat([e(b['cat'][:, j]) for j, e in enumerate(self.cat)], 1))
        i, t = self.img(b['img']), self.txt(b['txt'])
        ctx = torch.stack([i, t, m, c], 1)
        ia = self.norm_i(i + self.att_i(i[:, None], ctx, ctx, need_weights=False)[0][:, 0])
        ta = self.norm_t(t + self.att_t(t[:, None], ctx, ctx, need_weights=False)[0][:, 0])
        return self.head(torch.cat([ia, ta, m, c, ia * ta], 1)).squeeze(1)

def fit_coattn(k):
    return fit_nn_seeds('mlp_coattn', k, lambda y0: CoAttnMLP(len(COATT_IDX), CAT_DIMS, IMG.shape[1], y0=y0),
                        epochs=n_iter(60, 2), lr=1e-3, bs=512, patience=8, wd=1e-4)
run_cv('mlp_coattn', fit_coattn);
""")
md(r"""
### 3.4 FT-Transformer

Setiap fitur numerik menjadi token (`x·w + b` per fitur), kategori menjadi token embedding, ditambah token [CLS].
3 lapis transformer encoder (d = 64, 8 head, pre-norm); prediksi dari token [CLS].
""")
code(r"""
class FTTransformer(nn.Module):
    def __init__(self, n_num, cat_dims, d=64, layers=3, heads=8, drop=0.15, y0=6.4):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_num, d) * 0.1); self.b = nn.Parameter(torch.zeros(n_num, d))
        self.cat = nn.ModuleList([nn.Embedding(n, d) for n in cat_dims])
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.constant_(self.out[-1].bias, y0)
    def forward(self, b):
        x = b['num'][:, :, None] * self.w + self.b
        c = torch.stack([e(b['cat'][:, j]) for j, e in enumerate(self.cat)], 1)
        tok = torch.cat([self.cls.expand(len(x), -1, -1), x, c], 1)
        return self.out(self.enc(tok)[:, 0]).squeeze(1)

def fit_ftt(k):
    return fit_nn_seeds('ft_transformer', k, lambda y0: FTTransformer(len(NUM_NN), CAT_DIMS, y0=y0),
                        epochs=n_iter(40, 2), lr=3e-4, bs=256, patience=6, wd=1e-5)
run_cv('ft_transformer', fit_ftt);
""")
md("### 3.5 TabNet")
code(r"""
from pytorch_tabnet.tab_model import TabNetRegressor

def fit_tabnet(k):
    D, prep = neural_split(k)
    X = {r: np.hstack([d['num'], d['cat']]).astype(np.float32) for r, d in D.items()}
    n_num, ns = D['train']['num'].shape[1], n_iter(NN_SEEDS, 1)
    pv, pt = 0, 0
    for sd in range(ns):
        m = TabNetRegressor(n_d=32, n_a=32, n_steps=4, gamma=1.5, lambda_sparse=1e-4, cat_idxs=[n_num + j for j in range(len(CAT_COLS))],
                            cat_dims=CAT_DIMS, cat_emb_dim=4, optimizer_params={'lr': 2e-2},
                            scheduler_fn=torch.optim.lr_scheduler.StepLR, scheduler_params={'step_size': 10, 'gamma': 0.9},
                            seed=SEED + sd, verbose=0, device_name=DEVICE)
        m.fit(X['train'], D['train']['y'][:, None], eval_set=[(X['val'], D['val']['y'][:, None])], eval_metric=['mae'],
              loss_fn=nn.HuberLoss(delta=1.0), max_epochs=n_iter(150, 2), patience=20, batch_size=1024, virtual_batch_size=256,
              drop_last=True)
        print(f'      fold {k} seed {sd}: epoch terbaik {m.best_epoch}, MAE val {m.best_cost:.4f}')
        m.save_model(str(M6_DIR / f'tabnet_fold{k}_s{sd}'))
        pv = pv + m.predict(X['val'])[:, 0] / ns
        pt = pt + m.predict(X['test'])[:, 0] / ns
    pickle.dump(prep, open(M6_DIR / f'tabnet_fold{k}_prep.pkl', 'wb'))
    return pv, pt, D['val']['idx']
run_cv('tabnet', fit_tabnet);
""")

md("## 4. Hasil perbandingan")
code(r"""
ORDER = ['lightgbm', 'catboost', 'xgboost', 'tabnet', 'mlp_coattn', 'ft_transformer']
tab = pd.DataFrame({n: {**summarize(results[n]), 'waktu (menit)': results[n]['time_s'] / 60} for n in ORDER if n in results}).T.infer_objects()
FOLD_TR = FOLD[IS_TR]
REFS = {'(nb04) LightGBM parameter default': 'lgbm_all_ablation', '(nb02) LightGBM tanpa fitur multimodal': 'lgbm_tabular'}
for label, pname in REFS.items():                     # pembanding: fold & test sama, dari notebook lain
    if (PRED_DIR / f'{pname}_test.parquet').exists():
        o, t = load_preds(pname)
        fm = [metrics(Y_TR[FOLD_TR == k], o[FOLD_TR == k]) for k in range(N_FOLDS)]
        tab.loc[label] = pd.Series(summarize({'oof': o, 'test_pred': t, 'fold_metrics': fm}))
tab = tab.infer_objects()
tab.to_csv(REPORT_DIR / '06_models.csv')
num = [c for c in tab.columns if 'CI' not in c]
display(tab.style.format({c: '{:.4f}' for c in num}, na_rep='-').background_gradient(subset=['test SRC'], cmap='Greens')
        .background_gradient(subset=['test MAE'], cmap='Reds_r'))
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(20, 5))
names = [n for n in ORDER if n in results]
fsrc = pd.DataFrame({n: [m['SRC'] for m in results[n]['fold_metrics']] for n in names})
fsrc.plot(ax=axes[0], marker='o'); axes[0].set_xlabel('fold (blok waktu)'); axes[0].set_ylabel('SRC validasi')
axes[0].set_title('4. SRC per fold'); axes[0].set_xticks(range(N_FOLDS))
x = np.arange(len(names))
axes[1].bar(x - 0.2, [tab.loc[n, 'CV SRC'] for n in names], 0.4, label='CV'); axes[1].bar(x + 0.2, [tab.loc[n, 'test SRC'] for n in names], 0.4, label='test')
axes[1].set_xticks(x, names, rotation=20); axes[1].set_ylim(min(tab['test SRC'].min(), tab['CV SRC'].min()) - 0.05, None)
axes[1].legend(); axes[1].set_title('4. SRC CV vs test')
oof = pd.DataFrame({n: results[n]['oof'] for n in names})
sns.heatmap(oof.corr('spearman'), annot=True, fmt='.3f', cmap='mako', ax=axes[2], vmin=0.8, vmax=1)
axes[2].set_title('4. Korelasi prediksi OOF antar model\n(makin rendah = makin beragam = makin berguna untuk ensemble)')
plt.tight_layout(); savefig('model_comparison'); plt.show()
""")
md("### 4.1 Performa per kelompok: user lama vs baru, dan ujung distribusi")
code(r"""
seen = data.loc[~IS_TR, 'Uid'].isin(set(data.loc[IS_TR, 'Uid'])).values
rows = {}
for n in names:
    p = results[n]['test_pred']; m = metrics(Y_TE, p)
    rows[n] = {'SRC user lama': metrics(Y_TE[seen], p[seen])['SRC'], 'SRC user baru': metrics(Y_TE[~seen], p[~seen])['SRC'],
               'MAE bawah': m['MAE bawah'], 'MAE atas': m['MAE atas'],
               'std prediksi / std label': p.std() / Y_TE.std()}
display(pd.DataFrame(rows).T.round(4))
print('std prediksi < std label berarti model "konservatif" (menarik prediksi ke tengah), seperti temuan paper.')
json.dump({'models': names}, open(REPORT_DIR / '06_models_list.json', 'w'))
""")
md(r"""
## 5. Ringkasan

""" + STALE + r"""Semua model memakai 257 fitur yang sama, Huber loss, fold yang sama, dan prediksi test = rata-rata 5 model fold.

| Model | CV SRC | test SRC [CI 95%] | test MAE | MAE bawah | MAE atas | SRC user baru | std pred / std label | waktu (menit) |
|---|---|---|---|---|---|---|---|---|
| **LightGBM** | **0,7428** | **0,7354** [0,724; 0,746] | **1,210** | 1,844 | **1,635** | 0,635 | 0,82 | 6,7 |
| CatBoost | 0,7415 | 0,7328 [0,722; 0,744] | 1,238 | 1,765 | 1,715 | 0,632 | 0,84 | 12,5 |
| XGBoost | 0,7319 | 0,7284 [0,717; 0,739] | 1,235 | 1,876 | 1,702 | 0,624 | 0,83 | 1,7 |
| TabNet | 0,6739 | 0,7320 [0,720; 0,743] | 1,235 | 1,905 | 1,752 | 0,636 | 0,77 | 8,7 |
| MLP co-attention | 0,7162 | 0,7313 [0,719; 0,742] | 1,257 | **1,764** | 1,662 | **0,640** | 0,86 | 1,7 |
| FT-Transformer | 0,6785 | 0,7137 [0,702; 0,724] | 1,320 | 1,940 | 1,874 | 0,611 | 0,80 | 15,2 |
| *(nb02) LightGBM tabular saja* | – | 0,7086 | 1,269 | 1,883 | 1,826 | – | – | – |

**Kesimpulan:**
1. **Model tunggal terbaik: LightGBM** (CV dan test sama-sama tertinggi, MAE terkecil). Dibanding LightGBM tanpa fitur
   multimodal (notebook 02), fitur gambar & teks CLIP menambah +0,027 SRC dan menurunkan MAE 1,269 → 1,210.
2. **CatBoost** (target di-center, CPU; lihat 2.2): test SRC 0,7328, hampir menyamai LightGBM. Tanpa centering, Huber
   di CatBoost mulai dari 0 dan tidak stabil (SRC hanya ±0,51).
3. **Model neural bersaing di test, tetapi skor CV-nya lebih rendah.** TabNet (0,7320) dan MLP co-attention (0,7313)
   hanya ±0,004 di bawah LightGBM di test, padahal CV-nya tertinggal 0,03–0,07. Kemungkinan penyebab: skor CV berasal
   dari satu model per fold, sedangkan prediksi test adalah rata-rata 5 model fold; model neural lebih bervariasi
   antar-run sehingga paling diuntungkan oleh rata-rata ini. FT-Transformer paling lemah dan paling lambat.
4. **Semua model konservatif** (std prediksi 0,77–0,86 × std label): prediksi tertarik ke tengah, sama seperti temuan
   paper. Akibatnya error terbesar ada di postingan paling sepi dan paling populer.
5. **Keragaman sebagai bekal ensemble.** Model neural unggul di bagian yang berbeda: MLP co-attention terbaik untuk user
   baru (SRC 0,640) dan postingan paling sepi (MAE bawah 1,764), sedangkan boosting lebih baik di MAE keseluruhan.
   Kesalahan yang tidak sama persis inilah yang dimanfaatkan ensemble di notebook 07.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                                                'language_info': {'name': 'python'}, 'colab': {'provenance': []}, 'accelerator': 'GPU'})
nbf.write(nb, Path(sys.argv[1]) / 'notebooks' / '06_scenario_models.ipynb'); print('wrote 06')
