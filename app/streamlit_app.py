"""Aplikasi demo: prediksi popularitas postingan Flickr (replikasi HyperFusion). Jalankan: streamlit run app/streamlit_app.py"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import UnidentifiedImageError
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import core  # noqa: E402

st.set_page_config(page_title='Prediksi Popularitas Postingan', page_icon='📈', layout='wide')
WIB = dt.timezone(dt.timedelta(hours=7))
TEST_START = dt.date(2016, 1, 17)
FINAL = {'SRC': 0.7443, 'MAE': 1.2065}          # stacking ElasticNet (notebook 07)
PAPER = {'SRC': 0.7324, 'MAE': 1.2402}          # HyperFusion, ACM MM '25
MEMBERS = {'02': 'Anggota 1', '04': 'Anggota 2', '05': 'Anggota 3', '06': 'Anggota 4', '07': 'Anggota 5'}
SCENARIOS = [
    ('02', 'Preprocessing', '02_scenario_preprocessing',
     'Riwayat popularitas user dari 305 ribu postingan di luar sampel (`uh_*`) menaikkan SRC test LightGBM tabular '
     'dari 0,6705 ke 0,7086. Penanganan outlier (filter/capping IQR) tidak berpengaruh, jadi dipakai varian A '
     '(dibiarkan). CV acak terlalu optimis (0,896 vs test 0,710) karena identitas user bocor antar fold.'),
    ('04', 'Ablasi modalitas', '04_ablation',
     'Metadata (termasuk riwayat user) paling penting: tanpa metadata SRC turun 0,124. Visual menambah +0,025 di atas '
     'metadata, teks +0,034 di atasnya lagi, sedangkan fitur cross-modal tidak menambah. Fitur multimodal paling '
     'membantu user baru (SRC 0,532 → 0,636).'),
    ('05', 'Imbalance', '05_imbalance',
     'Tanpa penanganan imbalance tetap terbaik (SRC 0,7354). LDS, oversampling, dan SMOGN memperbaiki MAE di skor '
     'ekstrem, tetapi menurunkan SRC 0,003–0,005 secara signifikan.'),
    ('06', 'Perbandingan model', '06_models',
     'LightGBM terbaik (CV 0,7428; test 0,7354 / MAE 1,210), disusul CatBoost, TabNet, dan MLP co-attention. '
     'FT-Transformer paling lemah. Semua model cenderung konservatif: sebaran prediksi hanya 77–86% sebaran label.'),
    ('07', 'Ensemble (wajib)', '07_ensemble',
     'Ensemble menaikkan SRC ±0,009 di atas LightGBM tunggal (CI 95% di atas nol). Metode akhir dipilih dari CV: '
     'stacking ElasticNet (test SRC 0,7443, MAE 1,2065). Postingan user baru tetap paling sulit (SRC 0,650 vs 0,860 '
     'untuk user lama).'),
]


@st.cache_resource(show_spinner='Memuat data & model…')
def get_bundle():
    return core.load_bundle()


@st.cache_resource(show_spinner='Memuat CLIP (pertama kali butuh internet)…')
def get_clip(name):
    return core.ClipEncoder(name)


try:
    B = get_bundle()
except core.BundleError as e:
    st.error(f'{e}\n\nLangkah setup ada di `app/README.md`.')
    st.stop()
T = B.test
page = st.sidebar.radio('Halaman', ['Hasil penelitian', 'Jelajah data test', 'Coba prediksi'])
st.sidebar.caption('Final Project Data Mining · Kelompok 2\n\nData: SMP Challenge (Flickr), sampel 50 ribu postingan; '
                   'test = 10 ribu postingan terbaru (17 Jan – 29 Feb 2016).')


def fmt_ts(ts):
    return dt.datetime.fromtimestamp(int(ts), WIB).strftime('%d %b %Y, %H:%M WIB')


# ---------------------------------------------------------------- halaman 1
def page_results():
    st.title('Prediksi Popularitas Postingan Media Sosial')
    st.write('Replikasi **HyperFusion** (ACM MM \'25): fitur visual (CLIP), teks, metadata, dan riwayat user → '
             '6 model ber-Huber loss → ensemble. Skor popularitas = log₂(views/hari + 1).')
    c = st.columns(4)
    c[0].metric('SRC kita (ensemble akhir)', f"{FINAL['SRC']:.4f}", f"{FINAL['SRC'] - PAPER['SRC']:+.4f} vs paper")
    c[1].metric('MAE kita', f"{FINAL['MAE']:.4f}", f"{FINAL['MAE'] - PAPER['MAE']:+.4f} vs paper", delta_color='inverse')
    c[2].metric('SRC paper', f"{PAPER['SRC']:.4f}")
    c[3].metric('MAE paper', f"{PAPER['MAE']:.4f}")
    st.caption('Protokol berbeda: angka kita dari holdout temporal 10 ribu postingan (sampel 50 ribu), paper dari test '
               'resmi SMP Challenge. Perbandingan ini indikatif, bukan head-to-head.')
    for tab, (no, title, csv, text) in zip(st.tabs([f'{no} · {t}' for no, t, *_ in SCENARIOS]), SCENARIOS):
        with tab:
            st.caption(f'Notebook {no} · penanggung jawab: **{MEMBERS[no]}**')
            df = pd.read_csv(B.path / 'reports' / f'{csv}.csv', index_col=0)
            st.dataframe(df.style.format(precision=4, na_rep='–'), width='stretch')
            if 'test SRC' in df:
                d = df['test SRC'].dropna().sort_values()
                fig = px.bar(x=d.values, y=d.index, orientation='h', labels={'x': 'test SRC', 'y': ''}, text_auto='.4f')
                fig.update_layout(height=80 + 32 * len(d), margin=dict(l=0, r=0, t=10, b=0),
                                  xaxis_range=[d.min() - 0.02, d.max() + 0.01])
                st.plotly_chart(fig, width='stretch')
            st.info(text)


# ---------------------------------------------------------------- halaman 2
def page_explore():
    st.title('Jelajah data test')
    err = (T['pred_final'] - T['label']).abs()
    c = st.columns(3)
    cat = c[0].selectbox('Category', ['Semua'] + sorted(T['Category'].unique()), key='f_cat')
    usr = c[1].selectbox('User', ['Semua', 'User lama (ada di train)', 'User baru'], key='f_user')
    grp = c[2].selectbox('Kesalahan prediksi', ['Semua', 'Tepat (|error| ≤ 0,5)', 'Meleset (|error| > 1,5)'], key='f_err')
    m = pd.Series(True, index=T.index)
    if cat != 'Semua':
        m &= T['Category'] == cat
    if usr != 'Semua':
        m &= T['user_lama'] == usr.startswith('User lama')
    if grp != 'Semua':
        m &= err <= 0.5 if grp.startswith('Tepat') else err > 1.5
    sub = T[m]
    k = st.columns(3)
    k[0].metric('Postingan', f'{len(sub):,}')
    k[1].metric('SRC ensemble', f"{stats.spearmanr(sub['label'], sub['pred_final'])[0]:.4f}" if len(sub) > 2 else '–')
    k[2].metric('MAE ensemble', f"{err[m].mean():.4f}" if len(sub) else '–')

    photos = sub[sub['has_photo']]
    st.caption(f'{len(photos):,} postingan di filter ini punya foto di bundle (2.000 foto acak dari 10 ribu test).')
    if photos.empty:
        return
    per = 24
    n_pages = (len(photos) - 1) // per + 1
    pg = st.number_input('Halaman grid', 1, n_pages, 1, key='grid_page') if n_pages > 1 else 1
    pids = photos.index[(pg - 1) * per: pg * per]
    cols = st.columns(4)
    for i, pid in enumerate(pids):
        r = photos.loc[pid]
        with cols[i % 4]:
            st.image(str(B.photo_dir / f'{pid}.jpg'), width='stretch')
            if st.button(f"asli {r['label']:.1f} · prediksi {r['pred_final']:.1f}", key=f'd_{pid}', width='stretch'):
                st.session_state['detail'] = pid
    pid = st.session_state.get('detail')
    if pid in T.index:
        show_detail(pid)


def show_detail(pid):
    r = T.loc[pid]
    st.divider()
    st.subheader(f'Detail postingan {pid}')
    a, b = st.columns([1, 1.4])
    a.image(str(B.photo_dir / f'{pid}.jpg'), width='stretch')
    with b:
        st.markdown(f"**Judul:** {r['Title'] or '–'}  \n**Tag:** {r['Alltags'] or '–'}  \n"
                    f"**Kategori:** {r['Category']} › {r['Subcategory']} › {r['Concept']}  \n"
                    f"**Waktu:** {fmt_ts(r['post_ts'])}  \n"
                    f"**User:** {r['Uid']} ({'lama, ada di train' if r['user_lama'] else 'baru'})")
        c = st.columns(3)
        c[0].metric('Skor asli', f"{r['label']:.2f}", f"{2 ** r['label'] - 1:,.0f} views/hari", delta_color='off')
        c[1].metric('Prediksi ensemble', f"{r['pred_final']:.2f}", f"{2 ** r['pred_final'] - 1:,.0f} views/hari",
                    delta_color='off')
        c[2].metric('Error', f"{r['pred_final'] - r['label']:+.2f}")
        bars = pd.Series({n: r[f'pred_{n}'] for n in B.feat['model_names']} | {'ENSEMBLE AKHIR': r['pred_final']})
        fig = px.bar(x=bars.values, y=bars.index, orientation='h', labels={'x': 'prediksi skor', 'y': ''}, text_auto='.2f')
        fig.add_vline(x=r['label'], line_dash='dash', annotation_text='skor asli')
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width='stretch')


# ---------------------------------------------------------------- halaman 3
def page_predict():
    st.title('Coba prediksi')
    try:
        clip = get_clip(B.feat['clip_model'])
    except Exception as e:  # noqa: BLE001 (tanpa internet saat pertama kali, cache rusak, dll.)
        st.error(f'CLIP gagal dimuat: {e}\n\nJalankan app sekali dengan internet supaya model CLIP ter-cache.')
        return
    src = st.radio('Sumber isian', ['Form kosong', 'Ambil contoh dari data test'], horizontal=True, key='sumber')
    ex = None
    if src.startswith('Ambil'):
        opts = T.index[T['has_photo']]
        pid = st.selectbox('Postingan contoh', opts, key='contoh',
                           format_func=lambda p: f"{p} · {str(T.loc[p, 'Title'] or '(tanpa judul)')[:50]}")
        ex = core.example_inputs(pid, B)
    post0, prof0, act0, photo0 = ex or ({}, core.profile_of(None, B), core.activity_of(None, B), None)
    sfx = pid if ex else 'kosong'          # key widget ikut contoh → isian ter-reset saat contoh diganti

    left, right = st.columns([1, 1.3])
    with left:
        up = st.file_uploader('Foto', type=['jpg', 'jpeg', 'png', 'webp'], key=f'foto_{sfx}')
        photo = up.getvalue() if up else photo0
        if photo:
            try:
                st.image(photo, width='stretch')
            except Exception:  # noqa: BLE001
                st.error('File ini bukan gambar yang bisa dibaca.')
                photo = None
    with right:
        title = st.text_input('Judul', post0.get('title') or '', key=f'judul_{sfx}')
        tags = st.text_input('Tag (pisahkan dengan spasi)', post0.get('tags') or '', key=f'tag_{sfx}')
        h = B.train[['Category', 'Subcategory', 'Concept']].drop_duplicates()

        def pick(label, options, default, key):
            options = sorted(set(options) | ({default} if default else set()))
            return st.selectbox(label, options, index=options.index(default) if default in options else 0, key=key)
        c = st.columns(3)
        cat = pick('Category', h['Category'], post0.get('Category'), f'cat_{sfx}')
        sub = pick('Subcategory', h.loc[h.Category == cat, 'Subcategory'], post0.get('Subcategory'), f'sub_{sfx}_{cat}')
        con = pick('Concept', h.loc[h.Subcategory == sub, 'Concept'], post0.get('Concept'), f'con_{sfx}_{sub}')
        t0 = dt.datetime.fromtimestamp(post0['post_ts'], WIB) if ex else dt.datetime(2016, 2, 1, 19, 0, tzinfo=WIB)
        c = st.columns(2)
        day = c[0].date_input('Tanggal posting', t0.date(), min_value=TEST_START, key=f'tgl_{sfx}')
        clock = c[1].time_input('Jam posting (WIB)', t0.time(), key=f'jam_{sfx}')
        post_ts = int(dt.datetime.combine(day, clock, tzinfo=WIB).timestamp())

        kind = st.radio('User', ['User yang ada di data', 'User baru'], horizontal=True, key=f'ukind_{sfx}')
        if kind.startswith('User yang'):
            users = B.users.sort_values('n_posts', ascending=False)
            u0 = post0.get('uid')
            uid = st.selectbox('Pilih user', users.index, key=f'uid_{sfx}',
                               index=users.index.get_loc(u0) if u0 in users.index else 0,
                               format_func=lambda u: f"{u} · {users.loc[u, 'n_posts']} postingan di sampel, "
                                                     f"{users.loc[u, 'uh_count']} di riwayat")
            prof = prof0 if ex and uid == u0 else core.profile_of(uid, B)
            act_default = act0 if ex and uid == u0 else core.activity_of(uid, B)
        else:
            uid, act_default = None, core.activity_of(None, B)
            c = st.columns(3)
            prof = core.profile_of(None, B) | {
                'photo_count': c[0].number_input('Jumlah foto di akun', 1, 10_000_000, 500, key=f'pc_{sfx}'),
                'ispro': float(c[1].checkbox('Akun Pro', key=f'pro_{sfx}')),
                'has_user_desc': int(c[2].checkbox('Punya deskripsi profil', key=f'desc_{sfx}'))}
        with st.expander('Lanjutan: aktivitas user sebelum postingan ini'):
            c = st.columns(4)
            dsp = act_default['days_since_prev']
            act = {'user_prev_posts': c[0].number_input('Postingan sebelumnya', 0, value=max(0, int(act_default['user_prev_posts'])), key=f'a1_{sfx}_{uid}'),
                   'user_posts_prev_24h': c[1].number_input('Dalam 24 jam terakhir', 0, value=max(0, int(act_default['user_posts_prev_24h'])), key=f'a2_{sfx}_{uid}'),
                   'days_since_prev': c[2].number_input('Hari sejak postingan terakhir', 0.0, value=None if pd.isna(dsp) else max(0.0, float(dsp)), key=f'a3_{sfx}_{uid}'),
                   'user_same_text_prev': c[3].number_input('Judul+tag sama sebelumnya', 0, value=max(0, int(act_default['user_same_text_prev'])), key=f'a4_{sfx}_{uid}')}
            act['days_since_prev'] = np.nan if act['days_since_prev'] is None else act['days_since_prev']

    go = st.button('Prediksi', type='primary', disabled=not photo, key='prediksi',
                   help=None if photo else 'Upload foto dulu')
    if not go:
        return
    post = {'post_ts': post_ts, 'title': title, 'tags': tags, 'Category': cat, 'Subcategory': sub, 'Concept': con,
            'uid': uid, 'is_video': post0.get('is_video', 0), 'lat': post0.get('lat', np.nan),
            'lon': post0.get('lon', np.nan), 'geoacc': post0.get('geoacc', np.nan)}
    try:
        with st.spinner('Menghitung fitur (CLIP) & prediksi…'):
            out = core.predict(core.build_rows(post, prof, act, photo, B, clip), B)
    except UnidentifiedImageError:
        st.error('File ini bukan gambar yang bisa dibaca.')
        return
    st.divider()
    c = st.columns(4)
    c[0].metric('Skor popularitas', f"{out['score']:.2f}")
    c[1].metric('Perkiraan views/hari', f"{out['views_per_day']:,.0f}")
    c[2].metric('Persentil', f"{out['percentile']:.0f}", help='lebih populer dari sekian persen postingan train')
    if ex:
        r = T.loc[pid]
        c[3].metric('Skor asli postingan ini', f"{r['label']:.2f}", f"ensemble akhir: {r['pred_final']:.2f}", delta_color='off')
    d = pd.Series(out['contrib']).sort_values()
    fig = px.bar(x=d.values, y=d.index, orientation='h', color=d.values > 0, text_auto='+.2f',
                 color_discrete_map={True: '#2e7d32', False: '#c62828'},
                 labels={'x': f"kontribusi terhadap skor (rata-rata semua postingan = {out['base_value']:.2f})", 'y': ''})
    fig.update_layout(showlegend=False, height=300, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width='stretch')
    st.caption('Model live: rata-rata 5 model LightGBM (semua fitur, notebook 06), karena ensemble akhir butuh 6 model. '
               'Kontribusi = nilai SHAP dijumlah per kelompok fitur. Ensemble akhir hanya tersedia untuk data test.')


{'Hasil penelitian': page_results, 'Jelajah data test': page_explore, 'Coba prediksi': page_predict}[page]()
