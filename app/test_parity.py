"""Uji kesamaan fitur & prediksi aplikasi dengan training (butuh app/bundle dari notebook 08).

Jalankan dari root repo:  python app/test_parity.py [tabular] [edge] [multimodal] [predict]   (tanpa argumen = semua)
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import core  # noqa: E402

B = core.load_bundle()
PAR = pd.read_parquet(B.path / 'parity.parquet')
FEATS = B.feat['feature_names']
CLIP_COLS = [c for c in FEATS if c.startswith(('img_pca_', 'txt_pca_', 'tag_svd_'))] + B.feat['groups']['cross-modal']
CATS = ['Category_cat', 'Subcategory_cat']


def _tabular_row(pid, k):
    post, profile, activity, photo = core.example_inputs(pid, B)
    _, meta = core.prepare_photo(photo)
    return core.base_features(post, profile, activity, meta, B) | core.fold_features(post, B, k)


def check_tabular():
    cols = [c for c in FEATS if c not in CLIP_COLS]
    app = pd.DataFrame([_tabular_row(r.Pid, r.fold) for r in PAR[['Pid', 'fold']].itertuples()])
    bad = []
    for c in cols:
        if c in CATS:
            ok = (app[c].astype(str).values == PAR[c].astype(str).values).all()
        else:
            # uh_std di training memakai rumus jumlah kuadrat (cumsum) → galat pembulatan s/d ~4e-5 saat variansi ≈ 0
            atol = 1e-4 if c == 'uh_std' else 1e-6
            ok = np.allclose(app[c].astype(float).values, PAR[c].astype(float).values, atol=atol, equal_nan=True)
        if not ok:
            bad.append(c)
    assert not bad, f'kolom berbeda dari training: {bad}'
    print(f'check_tabular OK ({len(PAR)} baris, {len(cols)} kolom)')


def _img(mode, size):
    buf = io.BytesIO()
    Image.new(mode, size, 128 if mode == 'L' else (10, 200, 30, 255)[:len(mode)]).save(buf, 'PNG')
    return buf.getvalue()


def check_edge_cases():
    # (a) foto besar ber-alpha → JPEG RGB ≤ 500 px; grayscale asli → is_gray 1
    out, meta = core.prepare_photo(_img('RGBA', (4000, 3000)))
    im = Image.open(io.BytesIO(out))
    assert im.format == 'JPEG' and im.mode == 'RGB' and max(im.size) == 500, (im.format, im.mode, im.size)
    assert max(meta['orig_w'], meta['orig_h']) == 500 and meta['is_gray'] == 0, meta
    assert core.prepare_photo(_img('L', (300, 200)))[1]['is_gray'] == 1
    assert core.prepare_photo(_img('L', (3000, 2000)))[1]['is_gray'] == 1

    post, profile, activity, photo = core.example_inputs(PAR.Pid.iloc[0], B)
    _, meta = core.prepare_photo(photo)
    # (b) user baru → fallback global
    new = post | {'uid': None}
    ref = B.train[B.train.fold != 0]
    te = core.fold_features(new, B, 0)
    assert te['user_te_count'] == 0 and abs(te['user_te_mean'] - ref.label.mean()) < 1e-9 and np.isnan(te['user_te_std']), te
    bf = core.base_features(new, core.profile_of(None, B), core.activity_of(None, B), meta, B)
    assert bf['uh_count_log'] == 0 and abs(bf['uh_mean'] - B.feat['uh_global_mean']) < 1e-9, bf
    # (c) posting sebelum riwayat terakhir → gap dijepit 0
    u = B.users[B.users.uh_count > 0].index[0]
    early = post | {'uid': u, 'post_ts': int(B.users.loc[u, 'uh_last_ts']) - 86400 * 30}
    assert core.base_features(early, core.profile_of(u, B), core.activity_of(u, B), meta, B)['uh_gap_log'] == 0
    # (d) Concept baru → concept_te = sub_te, concept_freq = 0
    unk = post | {'Concept': '__baru__'}
    te = core.fold_features(unk, B, 0)
    assert abs(te['concept_te'] - te['sub_te']) < 1e-12 and te['concept_te_count'] == 0
    assert core.base_features(unk, profile, activity, meta, B)['concept_freq'] == 0
    print('check_edge_cases OK')


_CLIP, _EMB = None, {}


def _embeddings(pid):
    """(byte foto, embedding gambar, embedding teks, text_clip) per Pid, di-cache (CLIP di CPU lambat)."""
    global _CLIP
    if pid not in _EMB:
        _CLIP = _CLIP or core.ClipEncoder(B.feat['clip_model'])
        post, *_, photo = core.example_inputs(pid, B)
        jpeg, _ = core.prepare_photo(photo)
        text_clip = core.text_fields(post['title'], post['tags'])['text_clip']
        _EMB[pid] = (photo, _CLIP.image(jpeg), _CLIP.text(text_clip), text_clip)
    return _EMB[pid]


def check_multimodal():
    pids = PAR.Pid.unique()
    rows = []
    for i, pid in enumerate(pids, 1):
        print(f'  multimodal: CLIP {i}/{len(pids)}', end='\r', flush=True)
        _, img, txt, text_clip = _embeddings(pid)
        post = core.example_inputs(pid, B)[0]
        rows.append(core.multimodal_features(img, txt, text_clip, post, B))
    app = pd.DataFrame(rows)
    ref = PAR.drop_duplicates('Pid').set_index('Pid').loc[pids].reset_index()
    svd_cols = [c for c in CLIP_COLS if c.startswith('tag_svd_')]
    worst_svd = np.abs(app[svd_cols].values - ref[svd_cols].values).max()
    assert worst_svd <= 1e-5, f'TF-IDF/SVD berbeda: {worst_svd}'
    corr = {c: np.corrcoef(app[c].astype(float), ref[c].astype(float))[0, 1] for c in CLIP_COLS if c not in svd_cols}
    low = {c: round(v, 4) for c, v in corr.items() if not v > 0.99}
    assert not low, f'korelasi fitur CLIP < 0,99: {low}'
    assert np.all(core.tfidf_svd('', B) == 0)
    med = np.median(np.abs(app[list(corr)].values - ref[list(corr)].values))
    print(f'check_multimodal OK (SVD maks selisih {worst_svd:.1e}, korelasi CLIP min {min(corr.values()):.4f}, '
          f'selisih median {med:.4f})')


def check_predict():
    pids = PAR.Pid.unique()
    clip = core.ClipEncoder(B.feat['clip_model']) if _CLIP is None else _CLIP
    scores = []
    for i, pid in enumerate(pids, 1):
        print(f'  predict: {i}/{len(pids)}', end='\r', flush=True)
        post, profile, activity, photo = core.example_inputs(pid, B)
        out = core.predict(core.build_rows(post, profile, activity, photo, B, clip), B)
        assert abs(sum(out['contrib'].values()) + out['base_value'] - out['score']) < 1e-6, out
        assert abs(out['views_per_day'] - (2 ** out['score'] - 1)) < 1e-9 and 0 <= out['percentile'] <= 100
        scores.append(out['score'])
    ref = B.test.loc[pids, 'pred_lightgbm'].values
    src, mae = stats.spearmanr(scores, ref)[0], np.abs(np.array(scores) - ref).mean()
    assert src > 0.99 and mae < 0.05, f'prediksi app ≠ notebook 06: SRC {src:.4f}, selisih MAE {mae:.4f}'
    print(f'check_predict OK (SRC vs notebook 06 {src:.4f}, selisih rata-rata {mae:.4f})')


CHECKS = {'tabular': check_tabular, 'edge': check_edge_cases, 'multimodal': check_multimodal, 'predict': check_predict}

if __name__ == '__main__':
    for name in sys.argv[1:] or list(CHECKS):
        CHECKS[name]()
