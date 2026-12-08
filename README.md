# Prediksi Dropout Siswa — Jaya Jaya Institut 🎓

Aplikasi Streamlit untuk **Submission Akhir Dicoding 590 (Machine Learning Terapan)**:
memprediksi status akhir siswa — **Dropout / Masih terdaftar / Lulus** — dari data
pendaftaran, akademik semester 1–2, dan finansial, agar kampus bisa memberi bimbingan
kepada siswa berisiko putus kuliah sedini mungkin.

🔗 **Aplikasi live:** *(isi setelah deploy ke Streamlit Community Cloud)*
`https://dropout-jaya-jaya-institut.streamlit.app`

## Fitur

- **Prediksi 1 siswa** — formulir berbahasa Indonesia dengan label manusia (bukan kode
  angka), dikelompokkan: data diri, akademik sem 1 & 2, finansial, indikator makro.
  Hasil: kelas prediksi + probabilitas ketiga kelas + tingkat risiko
  (Tinggi ≥ 0,65 / Sedang 0,30–0,65 / Rendah < 0,30) + faktor pendorong risiko.
- **Prediksi massal (CSV)** — unggah CSV berformat sama seperti `students_data.csv`
  (pemisah `;`), skor semua baris, unduh hasil sebagai CSV.

## Kinerja model (data uji, n=885 — dilaporkan apa adanya)

| Metrik | Nilai |
|---|---|
| Akurasi | 73,1% |
| Macro-F1 | 0,682 |
| ROC-AUC (OvR) | 0,875 |
| PR-AUC Dropout | 0,863 |
| Dropout: presisi / recall | 0,788 / 0,708 |
| Masih terdaftar: presisi / recall | 0,426 / 0,528 |
| Lulus: presisi / recall | 0,836 / 0,819 |

Model: pipeline scikit-learn (OneHotEncoder + HistGradientBoosting, class_weight
balanced), dipilih dari **CV 5-fold macro-F1 (0,727)** — bukan dari metrik test.
Ambang risiko **0,65** dipilih dari analisis biaya: 1 dropout yang terlewat = 10×
biaya 1 intervensi yang tidak perlu, kapasitas bimbingan maks. 25% siswa
(pada ambang ini 24,1% siswa ditandai, recall dropout 0,634, presisi 0,845).

Data: 4.424 siswa (Lulus 49,9%, Dropout 32,1%, Masih terdaftar 17,9%).
Dataset: *Students' Dropout and Academic Success* (UCI).

## Jalankan lokal

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Buka http://localhost:8501 di browser.

## Struktur repo

```
app.py                    # aplikasi Streamlit
requirements.txt          # dependensi (versi ter-pin)
runtime.txt               # Python 3.12 (untuk Streamlit Cloud)
model/dropout_model.pkl   # model final (pipeline sklearn, 36 fitur)
```

## Catatan

Prediksi bersifat pendukung keputusan, bukan vonis — keputusan akhir tetap di tangan
manusia. Model tidak menggantikan penilaian dosen/wali.
