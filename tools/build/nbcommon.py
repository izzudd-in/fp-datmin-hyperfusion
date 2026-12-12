"""Shared code blocks for notebooks 04-08 (inserted verbatim into each notebook)."""

# Banner untuk bagian Ringkasan yang angkanya berasal dari run sebelumnya (hapus setelah angka diperbarui).
STALE = ('> ⚠️ **Angka di Ringkasan ini dari run 12 Des 2026, sebelum optimasi** (CLIP ViT-L/14, tuning LightGBM, '
         'rata-rata 3 seed model neural). Perbarui dari tabel hasil di atas setelah notebook ini dijalankan.\n\n')

SETUP = r'''
import os, sys, re, json, pickle, time, zipfile, io, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
warnings.filterwarnings('ignore')

N_SAMPLE   = 50_000
SEED       = 42
DRIVE_ROOT = '/content/drive/MyDrive/SEM7/fp-datmin-50k'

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
FEAT_DIR, MODEL_DIR, PRED_DIR, REPORT_DIR = (DATA_DIR / d for d in ('features', 'models', 'preds', 'reports'))
FIG_DIR = REPORT_DIR / 'figures' / NB_NAME
for d in (MODEL_DIR, PRED_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)
sns.set_theme(style='whitegrid'); plt.rcParams.update({'figure.dpi': 100, 'axes.titleweight': 'bold'})
def savefig(name):
    plt.savefig(FIG_DIR / f'{name}.png', dpi=150, bbox_inches='tight')
print('DATA_DIR:', DATA_DIR)
'''

LOAD = r'''
# ---------- data hasil notebook 02 & 03 ----------
base = pd.read_parquet(FEAT_DIR / 'base.parquet')
cfg = json.load(open(FEAT_DIR / 'preprocess_config.json'))
mcfg = json.load(open(FEAT_DIR / 'multimodal_config.json'))
mm = pd.read_parquet(FEAT_DIR / 'multimodal.parquet')
assert (mm['Pid'].values == base['Pid'].values).all(), 'urutan multimodal.parquet ≠ base.parquet'
data = pd.concat([base, mm.drop(columns='Pid')], axis=1)
for c in cfg['cat_cols']:
    raw_c = c.replace('_cat', '')
    data[c] = pd.Categorical(data[raw_c], categories=cfg['cat_levels'][raw_c])

TE_COLS = cfg['te_cols']
TE_TAB = pd.read_parquet(FEAT_DIR / 'target_enc.parquet')
TE = {(m, r): g.set_index('Pid')[TE_COLS] for (m, r), g in TE_TAB.groupby(['model', 'role'])}

IS_TR = (data['split'] == 'train').values
FOLD = data['fold'].values
N_FOLDS = cfg['n_folds']
LOW_T, HIGH_T = cfg['low_thr'], cfg['high_thr']

# ---------- kelompok fitur (modalitas) ----------
TEXT_STATS = ['n_tags', 'title_words', 'title_chars', 'has_title', 'camera_title', 'title_has_url']
IMG_META = ['orig_w', 'orig_h', 'aspect_log2', 'log_bytes', 'is_gray']
GEO = ['has_geo', 'lat', 'lon', 'geoacc']
USER_HIST = [c for c in TE_COLS if c.startswith('user_te')] + ['user_prev_posts_log', 'has_prev_post',
             'days_since_prev_log', 'user_posts_prev_24h', 'user_same_text_prev'] + \
            [c for c in cfg['num_cols'] if c.startswith('uh_')]          # riwayat user 305k
META = [c for c in cfg['num_cols'] if c not in TEXT_STATS + IMG_META] + cfg['cat_cols'] + TE_COLS
VISUAL = IMG_META + mcfg['img_pca_cols']
TEXT = TEXT_STATS + mcfg['txt_pca_cols'] + mcfg['tag_svd_cols']
CROSS = mcfg['cross_modal_cols']
ALL = META + VISUAL + TEXT + CROSS
CAT_COLS = cfg['cat_cols']
print(f'fitur: META {len(META)} | VISUAL {len(VISUAL)} | TEXT {len(TEXT)} | CROSS {len(CROSS)} | ALL {len(ALL)}')

def get_split(k, cols):
    """Matriks untuk model fold k (0..4) atau 'full'. Kolom target-encoding diambil sesuai role (nested, fold-safe)."""
    tr_mask = IS_TR if k == 'full' else IS_TR & (FOLD != k)
    masks = {'train': tr_mask, 'test': ~IS_TR}
    if k != 'full':
        masks['val'] = FOLD == k
    plain = [c for c in cols if c not in TE_COLS]
    tcols = [c for c in cols if c in TE_COLS]
    out = {}
    for role, m in masks.items():
        X = data.loc[m, plain].copy()
        if tcols:
            X[tcols] = TE[(str(k), role)].loc[data.loc[m, 'Pid'], tcols].values
        out[role] = (X[cols], data.loc[m, 'label'].values, np.where(m)[0])
    return out

# ---------- metrik ----------
def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    e = np.abs(y - p)
    return {'SRC': stats.spearmanr(y, p)[0], 'MAE': e.mean(), 'MAE bawah': e[y <= LOW_T].mean(), 'MAE atas': e[y >= HIGH_T].mean()}

def bootstrap_ci(y, p, n=1000, seed=SEED):
    y, p = np.asarray(y), np.asarray(p)
    idx = np.random.default_rng(seed).integers(0, len(y), (n, len(y)))
    src = np.array([stats.spearmanr(y[i], p[i])[0] for i in idx])
    mae = np.abs(y[idx] - p[idx]).mean(axis=1)
    (a, b), (c, d) = np.percentile(src, [2.5, 97.5]), np.percentile(mae, [2.5, 97.5])
    return {'SRC 95% CI': f'[{a:.4f}, {b:.4f}]', 'MAE 95% CI': f'[{c:.4f}, {d:.4f}]'}

def paired_delta(y, p1, p2, n=1000, seed=SEED):
    """Bootstrap berpasangan: selisih SRC & MAE (p1 − p2) dengan CI 95%."""
    y, p1, p2 = map(np.asarray, (y, p1, p2))
    idx = np.random.default_rng(seed).integers(0, len(y), (n, len(y)))
    ds = np.array([stats.spearmanr(y[i], p1[i])[0] - stats.spearmanr(y[i], p2[i])[0] for i in idx])
    dm = np.abs(y[idx] - p1[idx]).mean(1) - np.abs(y[idx] - p2[idx]).mean(1)
    return {'ΔSRC': ds.mean(), 'ΔSRC 95% CI': np.percentile(ds, [2.5, 97.5]).round(4).tolist(),
            'ΔMAE': dm.mean(), 'ΔMAE 95% CI': np.percentile(dm, [2.5, 97.5]).round(4).tolist()}

Y_TR, Y_TE = data.loc[IS_TR, 'label'].values, data.loc[~IS_TR, 'label'].values
PID_TR, PID_TE = data.loc[IS_TR, 'Pid'].values, data.loc[~IS_TR, 'Pid'].values

def summarize(res):
    """res: dict hasil CV (oof, test_pred, fold_metrics) → satu baris tabel."""
    fm = pd.DataFrame(res['fold_metrics'])
    row = {'CV SRC': fm['SRC'].mean(), 'CV SRC std': fm['SRC'].std(), 'CV MAE': fm['MAE'].mean()}
    row.update({f'test {k}': v for k, v in metrics(Y_TE, res['test_pred']).items()})
    row.update(bootstrap_ci(Y_TE, res['test_pred']))
    return row

def save_preds(name, res):
    pd.DataFrame({'Pid': PID_TR, 'oof': res['oof']}).to_parquet(PRED_DIR / f'{name}_oof.parquet', index=False)
    pd.DataFrame({'Pid': PID_TE, 'pred': res['test_pred']}).to_parquet(PRED_DIR / f'{name}_test.parquet', index=False)

def load_preds(name):
    o = pd.read_parquet(PRED_DIR / f'{name}_oof.parquet'); t = pd.read_parquet(PRED_DIR / f'{name}_test.parquet')
    assert (o['Pid'].values == PID_TR).all() and (t['Pid'].values == PID_TE).all()
    return o['oof'].values, t['pred'].values
'''

LGB = r'''
import lightgbm as lgb
# Parameter tetap untuk skenario (sama untuk semua varian); learning rate sedikit lebih besar & feature_fraction 0,5
# supaya waktu latih wajar dengan ±250 fitur.
LGB_PARAMS = {**cfg['lgb_params'], 'learning_rate': 0.05, 'feature_fraction': 0.5}

def run_lgb_cv(cols, params=None, prepare=None, keep_models=False, verbose=True):
    """5-fold CV (blok waktu) LightGBM. prepare(X, y, k) → (X, y, sample_weight) untuk perlakuan data latih."""
    params = params or LGB_PARAMS
    oof = np.zeros(IS_TR.sum()); test_pred = np.zeros((~IS_TR).sum()); fm, models = [], []
    pos = {i: j for j, i in enumerate(np.where(IS_TR)[0])}
    for k in range(N_FOLDS):
        s = get_split(k, cols)
        (Xa, ya, _), (Xb, yb, ib), (Xt, _, _) = s['train'], s['val'], s['test']
        w = None
        if prepare is not None:
            Xa, ya, w = prepare(Xa, ya, k)
        m = lgb.LGBMRegressor(**params)
        m.fit(Xa, ya, sample_weight=w, eval_set=[(Xb, yb)],
              callbacks=[lgb.early_stopping(200, first_metric_only=True, verbose=False)])
        pb = m.predict(Xb)
        oof[[pos[i] for i in ib]] = pb
        test_pred += m.predict(Xt) / N_FOLDS
        fm.append(metrics(yb, pb))
        if keep_models:
            models.append(m)
        if verbose:
            print(f'    fold {k}: SRC {fm[-1]["SRC"]:.4f}  MAE {fm[-1]["MAE"]:.4f}  ({m.best_iteration_} iterasi)', flush=True)
    return {'oof': oof, 'test_pred': test_pred, 'fold_metrics': fm, 'models': models}
'''
