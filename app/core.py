"""Logika aplikasi tanpa Streamlit: memuat bundle notebook 08, membangun fitur postingan baru, dan memprediksi.

Semua rumus fitur adalah salinan notebook 02 (tabular, target encoding, riwayat user) dan 03 (CLIP, PCA, TF-IDF,
cross-modal). Kesamaannya dengan training diuji oleh app/test_parity.py.
"""
import html
import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

BUNDLE_DIR = Path(os.environ.get('APP_BUNDLE', Path(__file__).parent / 'bundle'))
BUNDLE_FILES = ['features.json', 'transforms.npz', 'train_rows.parquet', 'users.parquet', 'test_posts.parquet',
                'parity.parquet'] + [f'lgbm_fold{k}.txt' for k in range(5)]
PROFILE = ['photo_count', 'ispro', 'photo_firstdatetaken', 'has_user_desc', 'user_desc_len', 'has_loc_desc',
           'has_pathalias', 'tz_offset_h', 'has_timezone']
ACT = ['user_prev_posts', 'user_posts_prev_24h', 'days_since_prev', 'user_same_text_prev']
IMG_MAX_SIDE, JPEG_QUALITY = 500, 90          # notebook 00
N_FOLDS = 5


class BundleError(RuntimeError):
    pass


@dataclass
class Bundle:
    path: Path
    models: list
    feat: dict
    tf: dict
    train: pd.DataFrame
    users: pd.DataFrame
    test: pd.DataFrame
    photo_dir: Path
    te_ref: list          # per fold: tabel agregat target encoding dari train fold ≠ k
    freq: dict            # frekuensi Subcategory/Concept di train


def _te_tables(ref):
    return {'gm': ref['label'].mean(),
            'user': ref.groupby('Uid')['label'].agg(['sum', 'count', 'std', 'min', 'max']),
            **{c: ref.groupby(c)['label'].agg(['sum', 'count']) for c in ['Category', 'Subcategory', 'Concept']}}


def load_bundle(path: Path = BUNDLE_DIR) -> Bundle:
    path = Path(path)
    missing = [f for f in BUNDLE_FILES if not (path / f).exists()]
    if missing:
        raise BundleError(f'bundle tidak lengkap di {path}: {missing}. Ekstrak app_bundle.zip (notebook 08) ke folder itu.')
    train = pd.read_parquet(path / 'train_rows.parquet')
    tf = dict(np.load(path / 'transforms.npz', allow_pickle=False))
    tf['vocab_index'] = {w: i for i, w in enumerate(tf['tfidf_vocab'])}
    return Bundle(path=path,
                  models=[lgb.Booster(model_file=str(path / f'lgbm_fold{k}.txt')) for k in range(N_FOLDS)],
                  feat=json.load(open(path / 'features.json', encoding='utf-8')), tf=tf, train=train,
                  users=pd.read_parquet(path / 'users.parquet'), test=pd.read_parquet(path / 'test_posts.parquet'),
                  photo_dir=path / 'photos',
                  te_ref=[_te_tables(train[train['fold'] != k]) for k in range(N_FOLDS)],
                  freq={c: train[c].value_counts() for c in ['Subcategory', 'Concept']})


# ---------------- teks (notebook 02 §2) ----------------
URL_RE = re.compile(r'(https?://\S+|www\.\S+|\b[\w-]+(\.[\w-]+)*\.(com|net|org|info|biz|co|io|me|de|fr|it|es|nl|uk|ru|jp|br|pl|be|ch|ca|au|tv)\b(/\S*)?)', re.I)
HTML_RE = re.compile(r'<[^>]+>')
DECOR_RE = re.compile(r'([*=\-_~#.|])\1{2,}')
CAMERA_RE = re.compile(r'^\s*(img|dsc|dscn|dscf|dcim|p\d{3}|_mg|sam|gopr|photo)[\s_-]*\d+', re.I)
URL_TITLE_RE = re.compile(r'https?://|www\.', re.I)


def _blank(s):
    return s is None or (isinstance(s, float) and np.isnan(s))


def clean_text(s) -> str:
    if _blank(s) or s == 'None':
        return ''
    s = html.unescape(html.unescape(str(s)))
    s = HTML_RE.sub(' ', s)
    s = URL_RE.sub(' ', s)
    s = DECOR_RE.sub(' ', s)
    return re.sub(r'\s+', ' ', s).strip().lower()


def clean_tags(s) -> list:
    seen, out = set(), []
    for t in str(s or '').lower().split():
        if t not in seen:
            seen.add(t); out.append(t)
    return out


def text_fields(title, tags) -> dict:
    raw = '' if _blank(title) else str(title)
    camera = int(bool(CAMERA_RE.match(raw)))
    title_clean = clean_text(raw)
    tag_list = clean_tags(tags)
    tags_clean = ' '.join(tag_list)
    sem = '' if camera else title_clean
    words = len(title_clean.split())
    return {'title_clean': title_clean, 'text_clip': (f'{sem}. {tags_clean}' if sem else tags_clean).strip(),
            'n_tags': len(tag_list), 'title_words': words, 'title_chars': len(title_clean), 'has_title': int(words > 0),
            'camera_title': camera, 'title_has_url': int(bool(URL_TITLE_RE.search(raw)))}


# ---------------- foto (notebook 00) ----------------
def prepare_photo(raw: bytes) -> tuple:
    """→ (byte JPEG yang dipakai CLIP, fitur ukuran gambar). Foto ≤ 500 px RGB JPEG dipakai apa adanya."""
    im = Image.open(io.BytesIO(raw))
    is_gray = int(im.mode == 'L')
    if max(im.size) <= IMG_MAX_SIDE:
        w, h, nbytes = im.width, im.height, len(raw)
        if im.format == 'JPEG' and im.mode == 'RGB':
            return raw, _img_meta(w, h, nbytes, is_gray)
        out = _reencode(im)
    else:
        out = _reencode(im)
        w, h = Image.open(io.BytesIO(out)).size
        nbytes = len(out)
    return out, _img_meta(w, h, nbytes, is_gray)


def _reencode(im):
    im = ImageOps.exif_transpose(im)
    if im.mode != 'RGB':
        im = im.convert('RGBA').convert('RGB') if 'A' in im.mode or im.mode == 'P' else im.convert('RGB')
    im.thumbnail((IMG_MAX_SIDE, IMG_MAX_SIDE), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, 'JPEG', quality=JPEG_QUALITY)
    return buf.getvalue()


def _img_meta(w, h, nbytes, is_gray):
    return {'orig_w': w, 'orig_h': h, 'aspect_log2': np.log2(w / h), 'log_bytes': np.log10(nbytes), 'is_gray': is_gray}


# ---------------- user ----------------
def profile_of(uid, b: Bundle) -> dict:
    if uid is not None and uid in b.users.index:
        return b.users.loc[uid, PROFILE].to_dict()
    return {'photo_count': np.nan, 'ispro': 0.0, 'photo_firstdatetaken': None, 'has_user_desc': 0, 'user_desc_len': 0.0,
            'has_loc_desc': 0, 'has_pathalias': 0, 'tz_offset_h': np.nan, 'has_timezone': 0}


def activity_of(uid, b: Bundle) -> dict:
    if uid is not None and uid in b.users.index:
        return b.users.loc[uid, ACT].to_dict()
    return {'user_prev_posts': 0, 'user_posts_prev_24h': 0, 'days_since_prev': np.nan, 'user_same_text_prev': 0}


def example_inputs(pid, b: Bundle) -> tuple:
    """Isian form dari satu postingan test: (post, profile, activity, byte foto atau None)."""
    r = b.test.loc[pid]
    post = {'post_ts': int(r['post_ts']), 'title': r['Title'], 'tags': r['Alltags'], 'Category': r['Category'],
            'Subcategory': r['Subcategory'], 'Concept': r['Concept'], 'uid': r['Uid'], 'is_video': int(r['is_video']),
            'lat': r['lat'], 'lon': r['lon'], 'geoacc': r['geoacc']}
    photo = b.photo_dir / f'{pid}.jpg'
    return (post, {c: r[c] for c in PROFILE}, {c: r[c] for c in ACT},
            photo.read_bytes() if photo.exists() else None)


def _acct_age(first_taken, post_dt, min_year):
    """Umur akun (notebook 02 §1.1): NaN kalau tanggal tidak valid."""
    txt = '' if _blank(first_taken) else str(first_taken)
    ft = pd.to_datetime(first_taken, errors='coerce') if txt else pd.NaT
    if pd.isna(ft) or ft.year < min_year or txt.startswith('2000-01-01 00:00:0') or ft > post_dt:
        return np.nan, 0
    return np.log1p((post_dt - ft).days), 1


def uh_features(uid, post_ts, b: Bundle) -> dict:
    """Riwayat popularitas user dari 305 ribu postingan (notebook 02 §4.1; semua riwayat < awal periode test)."""
    gm, m = b.feat['uh_global_mean'], b.feat['user_m']
    n = int(b.users.loc[uid, 'uh_count']) if uid is not None and uid in b.users.index else 0
    if n == 0:
        return {'uh_count_log': 0.0, 'uh_mean': gm, 'uh_std': np.nan, 'uh_recent5': np.nan, 'uh_last': np.nan,
                'uh_gap_log': np.nan}
    u = b.users.loc[uid]
    gap = max(0.0, (post_ts - u['uh_last_ts']) / 86400)
    return {'uh_count_log': np.log1p(n), 'uh_mean': (u['uh_sum'] + m * gm) / (n + m),
            'uh_std': u['uh_std'] if n > 1 else np.nan, 'uh_recent5': u['uh_recent5'], 'uh_last': u['uh_last'],
            'uh_gap_log': np.log1p(gap)}


# ---------------- fitur tabular (notebook 02 §1–3) ----------------
def base_features(post: dict, profile: dict, activity: dict, photo_meta: dict, b: Bundle) -> dict:
    dt = pd.to_datetime(post['post_ts'], unit='s')
    tz = profile['tz_offset_h']
    f = {'month': dt.month, 'is_weekend': int(dt.dayofweek >= 5),
         'hour_local': (dt.hour + dt.minute / 60 + tz) % 24 if not _blank(tz) else np.nan,
         'tz_offset_h': tz, 'has_timezone': profile['has_timezone']}
    for c, v, period in [('hour_utc', dt.hour, 24), ('dow', dt.dayofweek, 7), ('doy', dt.dayofyear, 365.25)]:
        f[f'{c}_sin'], f[f'{c}_cos'] = np.sin(2 * np.pi * v / period), np.cos(2 * np.pi * v / period)
    pc = profile['photo_count']
    f['log_photo_count'] = np.log10(pc) if not _blank(pc) else np.nan
    f['ispro'] = profile['ispro']
    f['acct_age_log'], f['first_taken_valid'] = _acct_age(profile['photo_firstdatetaken'], dt, b.feat['min_year'])
    for c in ['has_user_desc', 'user_desc_len', 'has_loc_desc', 'has_pathalias']:
        f[c] = profile[c]
    prev, gap = activity['user_prev_posts'], activity['days_since_prev']
    f.update({'user_prev_posts_log': np.log1p(prev), 'has_prev_post': int(prev > 0),
              'days_since_prev_log': np.log1p(gap) if not _blank(gap) else np.nan,
              'user_posts_prev_24h': activity['user_posts_prev_24h'], 'user_same_text_prev': activity['user_same_text_prev']})
    t = text_fields(post['title'], post['tags'])
    f.update({k: t[k] for k in ['n_tags', 'title_words', 'title_chars', 'has_title', 'camera_title', 'title_has_url']})
    has_geo = int(not _blank(post.get('lat')) and not _blank(post.get('lon')) and post.get('lat') != 0)   # lat 0 = kosong
    f.update({'has_geo': has_geo, 'lat': post.get('lat') if has_geo else np.nan,
              'lon': post.get('lon') if has_geo else np.nan, 'geoacc': post.get('geoacc') if has_geo else np.nan,
              'is_video': int(post.get('is_video', 0))})
    f.update(photo_meta)
    f['sub_freq'] = int(b.freq['Subcategory'].get(post['Subcategory'], 0))
    f['concept_freq'] = int(b.freq['Concept'].get(post['Concept'], 0))
    for c in ['Category', 'Subcategory']:   # level yang tidak ada di train → NaN (seperti pd.Categorical di notebook 02)
        f[c + '_cat'] = post[c] if post[c] in b.feat['cat_levels'][c] else np.nan
    f.update(uh_features(post['uid'], post['post_ts'], b))
    return f


def fold_features(post: dict, b: Bundle, k: int) -> dict:
    """Target encoding untuk model fold k (fungsi target_encode notebook 02; referensi = train fold ≠ k)."""
    t = b.te_ref[k]
    gm, um, cm = t['gm'], b.feat['user_m'], b.feat['cat_m']
    uid = post['uid']
    us = t['user'].loc[uid] if uid is not None and uid in t['user'].index else None
    n = float(us['count']) if us is not None else 0.0
    f = {'user_te_mean': ((us['sum'] if us is not None else 0.0) + um * gm) / (n + um), 'user_te_count': n,
         'user_te_std': us['std'] if us is not None else np.nan, 'user_te_min': us['min'] if us is not None else np.nan,
         'user_te_max': us['max'] if us is not None else np.nan}

    def smooth(col, prior):
        st = t[col]
        s, c = (float(st.loc[post[col], 'sum']), float(st.loc[post[col], 'count'])) if post[col] in st.index else (0.0, 0.0)
        return (s + cm * prior) / (c + cm), c
    f['cat_te'], _ = smooth('Category', gm)
    f['sub_te'], _ = smooth('Subcategory', f['cat_te'])
    f['concept_te'], f['concept_te_count'] = smooth('Concept', f['sub_te'])
    return f


# ---------------- CLIP & fitur multimodal (notebook 03) ----------------
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
TOKEN_RE = re.compile(r'[^\s.,]+')


class ClipEncoder:
    """CLIP di CPU (fp32). Training memakai fp16 di GPU, jadi embedding sedikit berbeda (korelasi > 0,99)."""

    def __init__(self, name: str = 'openai/clip-vit-base-patch16'):
        import torch
        import torchvision.transforms as T
        from transformers import CLIPModel, CLIPTokenizerFast
        self.torch = torch
        self.model = CLIPModel.from_pretrained(name, torch_dtype=torch.float32).eval()
        self.tok = CLIPTokenizerFast.from_pretrained(name)
        size = self.model.config.vision_config.image_size
        self.transform = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size),
                                    T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])

    @staticmethod
    def _emb(out):
        if not hasattr(out, 'image_embeds') and hasattr(out, 'shape'):
            return out
        for k in ('image_embeds', 'text_embeds', 'pooler_output'):
            if getattr(out, k, None) is not None:
                return getattr(out, k)
        raise TypeError(type(out))

    def _norm(self, out):
        v = self._emb(out)[0].float().numpy()
        return v / max(np.linalg.norm(v), 1e-8)

    def image(self, jpeg: bytes) -> np.ndarray:
        with self.torch.no_grad():
            x = self.transform(Image.open(io.BytesIO(jpeg)).convert('RGB'))[None]
            return self._norm(self.model.get_image_features(pixel_values=x))

    def text(self, s: str) -> np.ndarray:
        with self.torch.no_grad():
            tok = self.tok([s], padding=True, truncation=True, max_length=77, return_tensors='pt')
            return self._norm(self.model.get_text_features(**tok))


def prompt(x: str) -> str:
    """Prompt kategori notebook 03."""
    return 'a photo of ' + x.replace('&', ', ').replace('_', ' ').lower()


def tfidf_svd(text_clip: str, b: Bundle) -> np.ndarray:
    """TfidfVectorizer(token [^\\s.,]+, lowercase, sublinear tf, l2) → TruncatedSVD, tanpa sklearn."""
    voc, idf = b.tf['vocab_index'], b.tf['tfidf_idf']
    counts = {}
    for t in TOKEN_RE.findall((text_clip or '').lower()):
        if t in voc:
            counts[voc[t]] = counts.get(voc[t], 0) + 1
    v = np.zeros(len(idf))
    for i, c in counts.items():
        v[i] = (1 + np.log(c)) * idf[i]
    n = np.linalg.norm(v)
    return (v / n if n > 0 else v) @ b.tf['svd_comp'].T


def multimodal_features(img: np.ndarray, txt: np.ndarray, text_clip: str, post: dict, b: Bundle) -> dict:
    tf = b.tf
    f = {}
    for name, e in [('img', img), ('txt', txt)]:
        f.update({f'{name}_pca_{i}': v for i, v in enumerate((e - tf[f'pca_{name}_mean']) @ tf[f'pca_{name}_comp'].T)})
    f.update({f'tag_svd_{i}': v for i, v in enumerate(tfidf_svd(text_clip, b))})

    def emb_of(col):   # embedding prompt kategori; kategori di luar 50k sampel → None (fitur jadi NaN)
        names = list(tf[f'prompt_{col}_names'])
        return tf[f'prompt_{col}_emb'][names.index(post[col])] if post[col] in names else None
    ec, es = emb_of('Concept'), emb_of('Subcategory')
    S = tf['prompt_Subcategory_emb'] @ img
    f['sim_img_txt'] = float(img @ txt)
    f['sim_img_concept'] = float(img @ ec) if ec is not None else np.nan
    f['sim_img_subcat'] = float(img @ es) if es is not None else np.nan
    f['sim_txt_concept'] = float(txt @ ec) if ec is not None else np.nan
    true = float(img @ es) if es is not None else np.nan
    f['subcat_rank_img'] = (S > true).sum() / (len(S) - 1) if es is not None else np.nan
    f['subcat_margin_img'] = true - S.max()
    return f


def build_rows(post: dict, profile: dict, activity: dict, photo_raw: bytes, b: Bundle, clip: ClipEncoder) -> pd.DataFrame:
    """5 baris fitur (baris k untuk model fold k) dengan urutan kolom persis seperti model."""
    if not photo_raw:
        raise ValueError('foto wajib ada')
    jpeg, meta = prepare_photo(photo_raw)
    text_clip = text_fields(post['title'], post['tags'])['text_clip']
    common = base_features(post, profile, activity, meta, b) | multimodal_features(
        clip.image(jpeg), clip.text(text_clip), text_clip, post, b)
    rows = pd.DataFrame([common | fold_features(post, b, k) for k in range(N_FOLDS)])[b.feat['feature_names']]
    for c in rows.columns:
        if c.endswith('_cat'):
            rows[c] = pd.Categorical(rows[c], categories=b.feat['cat_levels'][c[:-4]])
        else:
            rows[c] = rows[c].astype(float)
    return rows


def predict(rows: pd.DataFrame, b: Bundle) -> dict:
    """Rata-rata 5 model LightGBM (baris k → model k) + kontribusi SHAP per kelompok modalitas."""
    contrib = np.mean([m.predict(rows.iloc[[k]], pred_contrib=True)[0] for k, m in enumerate(b.models)], axis=0)
    names = b.feat['feature_names']
    score = float(np.mean([m.predict(rows.iloc[[k]])[0] for k, m in enumerate(b.models)]))
    by_feat = dict(zip(names, contrib[:-1]))
    return {'score': score, 'views_per_day': 2 ** score - 1,
            'percentile': float(np.interp(score, b.feat['label_quantiles'], np.arange(101))),
            'contrib': {g: float(sum(by_feat[c] for c in cols)) for g, cols in b.feat['groups'].items()},
            'base_value': float(contrib[-1])}
