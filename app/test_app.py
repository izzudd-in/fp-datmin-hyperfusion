"""Uji asap UI Streamlit (butuh app/bundle). Jalankan dari root repo:  python app/test_app.py"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

PAGES = ['Hasil penelitian', 'Jelajah data test', 'Coba prediksi']

at = AppTest.from_file(str(Path(__file__).parent / 'streamlit_app.py'), default_timeout=300).run()
assert not at.exception, at.exception
for p in PAGES:
    at.sidebar.radio[0].set_value(p).run()
    assert not at.exception, (p, at.exception)
    assert not at.error, (p, [e.value for e in at.error])

at.radio(key='sumber').set_value('Ambil contoh dari data test').run()
assert not at.exception, at.exception
at.button(key='prediksi').click().run()
assert not at.exception, at.exception
labels = [m.label for m in at.metric]
assert 'Skor popularitas' in labels, labels

at.sidebar.radio[0].set_value('Jelajah data test').run()
at.selectbox(key='f_err').set_value('Meleset (|error| > 1,5)').run()
assert not at.exception, at.exception
print('test_app OK')
