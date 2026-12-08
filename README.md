# Prediksi Dropout Siswa — Jaya Jaya Institut

Submission Akhir — Belajar Penerapan Data Science (Dicoding, kelas 590)

Aplikasi ini membantu **Jaya Jaya Institut** mendeteksi sedini mungkin siswa yang
berisiko dropout, agar dapat diberi bimbingan khusus sebelum terlambat. Solusi
terdiri dari model machine learning, dashboard monitoring, dan prototype Streamlit
yang sudah ter-deploy di cloud.

- **Prototype (Streamlit Community Cloud):** https://dropout-jaya-jaya-institut.streamlit.app/
- **Repository:** https://github.com/ahmadfajarpermadi/dropout-jaya-jaya-institut
- **Dataset:** Students' performance — https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md

## Business Understanding

Jaya Jaya Institut adalah perguruan tinggi yang berdiri sejak tahun 2000 dan telah
mencetak banyak lulusan dengan reputasi yang sangat baik. Namun di balik reputasi
tersebut, institusi ini menghadapi masalah besar: banyak siswa yang tidak
menyelesaikan pendidikannya alias dropout. Dari 4.424 siswa dalam data yang
dianalisis, sebanyak 1.421 siswa (32,1%) berstatus dropout, sementara hanya 2.209
siswa (49,9%) yang lulus dan 794 siswa (17,9%) masih terdaftar. Angka dropout
sebesar hampir sepertiga dari seluruh siswa bukan sekadar angka statistik — setiap
siswa yang putus kuliah berarti hilangnya biaya pendidikan yang sudah dikeluarkan
keluarga, hilangnya potensi lulusan bagi institusi, dan menurunnya reputasi kampus
di mata calon mahasiswa baru.

Selama ini institusi baru mengetahui seorang siswa bermasalah setelah ia sudah
berhenti kuliah, ketika intervensi sudah terlambat. Padahal tanda-tanda awal
sebenarnya sudah terlihat sejak awal perkuliahan: siswa yang menunggak uang
kuliah, siswa yang tidak lulus satu pun mata kuliah di semester pertama, dan
siswa yang memiliki tunggakan (debtor) menunjukkan tingkat dropout yang jauh di
atas rata-rata. Jika tanda-tanda ini dikenali sejak dini, tim akademik dan
kemahasiswaan masih punya waktu untuk bertindak — menghubungi siswa, menawarkan
keringanan pembayaran, pendampingan akademik, atau konseling — sebelum siswa
memutuskan berhenti.

Karena itu proyek ini dibangun dengan dua tujuan yang saling melengkapi. Pertama,
membangun model machine learning yang dapat memprediksi risiko dropout seorang
siswa sedini mungkin, lengkap dengan tingkat risiko (Tinggi, Sedang, Rendah) agar
tim kampus tahu siapa yang harus diprioritaskan. Kedua, membangun dashboard yang
membantu pimpinan dan tim akademik memahami data siswa secara menyeluruh serta
memonitor performa siswa dan model dari waktu ke waktu. Dengan kedua alat ini,
keputusan bimbingan tidak lagi berdasarkan firasat, melainkan berdasarkan bukti
dari data.

Proyek ini dikerjakan mengikuti seluruh tahapan data science: business
understanding, pemahaman dan persiapan data, pemodelan dengan validasi silang dan
tuning, evaluasi yang jujur termasuk analisis biaya ambang keputusan, serta
deployment dalam bentuk prototype Streamlit yang dapat diakses secara remote.
Semua angka dalam dokumen ini memakai penyebut yang sama, yaitu 4.424 siswa,
kecuali bila dinyatakan lain secara eksplisit (misalnya evaluasi model memakai
data uji sebanyak 885 siswa).

## Permasalahan Bisnis

- Tingkat dropout Jaya Jaya Institut sangat tinggi: 32,1% dari 4.424 siswa
  (1.421 siswa) tidak menyelesaikan studinya.
- Institusi terlambat mengetahui siswa bermasalah: status dropout baru terlihat
  setelah siswa berhenti, sehingga bimbingan khusus tidak sempat diberikan.
- Tim akademik belum memiliki cara yang sistematis untuk menentukan siswa mana
  yang paling membutuhkan intervensi lebih dulu, padahal kapasitas bimbingan
  terbatas dan tidak semua siswa dapat didampingi secara intensif.
- Faktor penyebab dropout belum terpetakan secara kuantitatif: belum diketahui
  faktor mana yang paling kuat mendorong dropout, kelompok siswa mana yang
  paling rentan, dan sejak kapan risiko itu sudah dapat dikenali.
- Pimpinan belum memiliki sarana untuk memahami data siswa dan memonitor
  performa siswa secara menyeluruh dalam satu tempat.

## Data

- **Sumber:** Students' performance (Students' Dropout and Academic Success),
  https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md
- **Jumlah data:** 4.424 siswa, 36 fitur (data pendaftaran, akademik semester 1
  dan 2, finansial, serta indikator makroekonomi). Tidak ada baris tanpa label:
  semua 4.424 siswa memiliki status akhir (Lulus, Dropout, atau Masih
  terdaftar), sehingga seluruh analisis memakai penyebut 4.424.
- **Target:** `Target` dengan tiga kelas — Dropout (1.421 siswa; 32,1%),
  Enrolled / masih terdaftar (794 siswa; 17,9%), Graduate / lulus (2.209 siswa;
  49,9%).
- **Pembagian data:** 3.539 siswa untuk latih (80%) dan 885 siswa untuk uji (20%),
  dengan stratifikasi agar proporsi ketiga kelas sama di kedua bagian.

### Temuan utama (semua memakai penyebut 4.424 siswa)

| Faktor | Tingkat dropout | Jumlah (n) |
|---|---|---|
| Uang kuliah menunggak | 86,6% | 457 dari 528 siswa |
| 0 mata kuliah lulus semester 1 | 79,4% | 570 dari 718 siswa |
| Punya tunggakan (debtor) | 62,0% | 312 dari 503 siswa |
| Usia saat mendaftar 26–30 tahun | 59,8% | banding usia 17–20 tahun: 21,2% |
| Laki-laki | 45,1% | banding perempuan: 25,1% |
| Kuliah malam | 42,9% | banding kuliah siang: 30,8% |
| Tanpa beasiswa | 38,7% | banding penerima beasiswa: 12,2% |
| Jalur masuk usia di atas 23 tahun | 55,4% | n = 785 siswa |
| Program studi Ekuinokultur | 55,3% | n = 141 siswa |
| Program studi Teknik Informatika | 54,1% | n = 170 siswa |
| Program studi Keperawatan (terendah) | 15,4% | n = 766 siswa |

Pola yang paling menonjol: masalah finansial dan kegagalan akademik di semester
awal hampir memastikan dropout. Siswa yang uang kuliahnya menunggak dropout
86,6%, dan siswa yang tidak lulus satu pun mata kuliah di semester pertama
dropout 79,4%. Kedua sinyal ini sudah terlihat sejak semester pertama, sehingga
intervensi dini sangat mungkin dilakukan.

## Modeling

Model dipilih berdasarkan **cross-validation 5-fold (macro-F1)**, bukan dari
metrik data uji. Tiga model dibandingkan dengan GridSearchCV dan
`class_weight="balanced"` untuk menangani ketidakseimbangan kelas.

| Model | CV macro-F1 (5-fold) | Akurasi uji | Macro-F1 uji |
|---|---|---|---|
| Logistic Regression | 0,716 | 73,8% | 0,702 |
| Random Forest | 0,716 | 75,1% | 0,703 |
| **HistGradientBoosting (terpilih)** | **0,727** | **73,1%** | **0,682** |

Model terpilih adalah **HistGradientBoosting** (learning rate 0,05; max_iter 300;
max_leaf_nodes 15) dalam pipeline scikit-learn bersama OneHotEncoder untuk
fitur kategorikal. Model ini dipilih karena CV macro-F1-nya tertinggi (0,727),
meskipun akurasi ujinya sedikit di bawah Random Forest — keputusan memakai CV
agar pemilihan model tidak terkontaminasi data uji.

### Deteksi dini: seberapa awal risiko bisa dikenali?

| Data yang dipakai | Macro-F1 uji | Recall Dropout |
|---|---|---|
| Saat pendaftaran saja | 0,555 | 0,616 |
| + semester 1 | 0,659 | 0,683 |
| Lengkap (+ semester 2) | 0,682 | 0,708 |

Risiko sudah dapat dikenali sejak pendaftaran (macro-F1 0,555), membaik setelah
semester 1 (0,659), dan terbaik dengan data lengkap (0,682). Artinya, kampus
tidak perlu menunggu sampai semester 2 untuk mulai mendampingi siswa berisiko.

### Ambang keputusan berbasis biaya

Ambang default 0,5 tidak dipakai begitu saja. Dengan asumsi 1 dropout yang
terlewat merugikan 10 kali lipat dibanding 1 intervensi yang tidak perlu
(COST_FN = 10, COST_FP = 1) dan kapasitas bimbingan maksimal 25% siswa, ambang
terpilih adalah **0,65**. Pada data uji (n = 885), ambang ini menandai 24,1%
siswa, dengan recall Dropout 0,634, presisi Dropout 0,845, 104 dropout terlewat
(FN) dan 33 siswa salah ditandai (FP). Precision@10% = 1,00: dari 10% siswa
dengan skor risiko tertinggi, semuanya benar-benar dropout.

### Penjelasan model (SHAP, 400 siswa uji, kelas Dropout)

| Fitur | Rata-rata \|SHAP\| |
|---|---|---|
| Mata kuliah lulus semester 2 | 0,916 |
| Uang kuliah menunggak | 0,476 |
| Mata kuliah lulus semester 1 | 0,235 |
| Usia saat mendaftar | 0,219 |
| Tingkat pengangguran | 0,205 |
| Nilai masuk | 0,184 |

Hasil SHAP sejalan dengan temuan EDA: keberhasilan akademik dan status
pembayaran uang kuliah adalah pendorong risiko terbesar.

### Fairness check

Model diperiksa per kelompok pada data uji (n = 885). Tingkat penandaan
(flagged rate) laki-laki 39,0% berbanding perempuan 23,2%, dan tanpa beasiswa
35,0% berbanding penerima beasiswa 8,3% — sejalan dengan tingkat dropout yang
memang lebih tinggi pada kelompok tersebut. Namun selisih false positive rate
perlu dipantau (laki-laki 0,112 vs perempuan 0,081; tanpa beasiswa 0,116 vs
penerima beasiswa 0,032) agar kelompok yang sudah rentan tidak semakin
dirugikan oleh kesalahan penandaan. Recall Dropout relatif merata
(0,698–0,717) antar kelompok gender dan status beasiswa.

## Evaluasi (data uji, n = 885)

| Metrik | Nilai |
|---|---|
| Akurasi | 73,1% |
| Macro-F1 | 0,682 |
| ROC-AUC (OvR) | 0,875 |
| PR-AUC kelas Dropout | 0,863 |
| Dropout: presisi / recall / F1 | 0,788 / 0,708 / 0,746 |
| Enrolled: presisi / recall / F1 | 0,426 / 0,528 / 0,472 |
| Graduate: presisi / recall / F1 | 0,836 / 0,819 / 0,827 |

Confusion matrix (baris = status sebenarnya, kolom = prediksi; urutan Dropout,
Enrolled, Graduate): `[[201, 53, 30], [34, 84, 41], [20, 60, 362]]`. Akurasi
73,1% dihitung dari matriks ini: (201 + 84 + 362) / 885.

Keterbatasan yang dilaporkan apa adanya: kelas Enrolled (masih terdaftar) adalah
yang tersulit diprediksi (F1 0,472) karena statusnya berada di antara dropout dan
lulus. Model paling andal untuk membedakan Dropout dari Graduate. Prediksi
bersifat pendukung keputusan, bukan vonis — keputusan akhir tetap di tangan
manusia.

## Dashboard

Dashboard dibuat dengan **Metabase** dan berisi **17 kartu** dalam satu halaman:
distribusi status siswa, prediksi model vs status, uang kuliah, beasiswa,
tunggakan, kelompok mata kuliah lulus semester 1, kelompok usia, program studi
(17 program studi tampil semua), jenis kelamin, waktu kuliah, jalur masuk,
kuartil nilai masuk, serta lima KPI dengan penyebut 4.424 siswa: Total Siswa
4.424, Dropout Rate 32,1%, Siswa Dropout 1.421, Berisiko Tinggi (Model) 1.222,
dan Akurasi Test 73,1%.

- **Screenshot:** `ahmadfajar_permadi-dashboard.png` (1600 × 2750 piksel, 17 kartu)
- **File database Metabase:** `metabase.db.mv.db` (disertakan dalam ZIP submission;
  buka dengan Metabase, lalu impor file ini sebagai application database)
- **Kredensial reviewer:** email `root@mail.com`, password `root123`

**Catatan penting tentang angka di dashboard — mohon dibaca sebelum menilai.**
Chart "Prediksi model vs Status (n)" memakai prediksi model atas **seluruh
4.424 siswa (full-data)**. Angka diagonal 92,9% pada chart itu adalah akurasi
in-sample (model memprediksi data yang juga dipakai melatihnya), sehingga
**bukan** ukuran performa model yang sebenarnya. Satu-satunya angka akurasi
yang valid sebagai evaluasi adalah **KPI "Akurasi Test (%)" = 73,1%**, yang
dihitung dari confusion matrix pada data uji (n = 885) dan dijelaskan
demikian pada deskripsi kartunya. Semua KPI lain memakai penyebut 4.424 siswa.

## Prototype Machine Learning (Streamlit)

**Aplikasi live:** https://dropout-jaya-jaya-institut.streamlit.app/

Prototype menyediakan dua mode:

- **Prediksi 1 siswa** — formulir berbahasa Indonesia dengan label yang mudah
  dibaca (bukan kode angka), dikelompokkan menjadi 5 bagian: data diri,
  akademik semester 1 dan 2, finansial, serta indikator makro. Hasilnya berupa
  kelas prediksi, probabilitas ketiga kelas, tingkat risiko (Tinggi ≥ 0,65;
  Sedang 0,30–0,65; Rendah < 0,30), dan faktor pendorong risiko.
- **Prediksi massal (CSV)** — unggah berkas CSV berformat sama seperti
  `students_data.csv` (pemisah `;`, kolom sama dengan dataset), aplikasi memberi
  skor pada semua baris termasuk baris tanpa label, lalu hasilnya dapat diunduh
  sebagai CSV. Format input dan output terdokumentasi di dalam aplikasi.

Metrik model yang ditampilkan di antarmuka aplikasi adalah metrik data uji
yang jujur (akurasi 73,1%, macro-F1 0,682), bukan angka in-sample.

### Menjalankan prototype secara lokal

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Buka http://localhost:8501 di browser. Dependensi ter-pin di `requirements.txt`
(streamlit 1.68.0, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.5, joblib 1.6.0,
matplotlib 3.11.2; Python 3.12, lihat `runtime.txt`).

## Conclusion

Jaya Jaya Institut menghadapi tingkat dropout 32,1% (1.421 dari 4.424 siswa) —
hampir sepertiga siswa tidak menyelesaikan studinya. Masalah ini bukan tanpa
pola: dropout terkonsentrasi pada siswa yang menunggak uang kuliah (86,6%),
siswa yang tidak lulus satu pun mata kuliah di semester pertama (79,4%), dan
siswa yang memiliki tunggakan (62,0%), serta lebih tinggi pada laki-laki
(45,1% vs perempuan 25,1%), mahasiswa malam (42,9% vs siang 30,8%), siswa
tanpa beasiswa (38,7% vs penerima 12,2%), dan pendaftar usia 26–30 tahun
(59,8% vs usia 17–20 tahun 21,2%).

Model HistGradientBoosting yang dibangun dapat mengenali risiko dropout sejak
pendaftaran (macro-F1 0,555) dan semakin akurat setelah semester 1 (0,659),
dengan performa akhir akurasi uji 73,1%, macro-F1 0,682, ROC-AUC 0,875, dan
PR-AUC Dropout 0,863. Dengan ambang berbasis biaya 0,65, model menandai 24,1%
siswa untuk bimbingan dengan presisi 0,845 — artinya dari setiap 100 siswa yang
ditandai, sekitar 85 benar-benar berisiko dropout, sehingga kapasitas bimbingan
yang terbatas tidak terbuang. Dashboard 17 kartu memberi pimpinan gambaran
menyeluruh tentang siapa siswa yang berisiko dan mengapa, sementara prototype
Streamlit yang sudah live memungkinkan tim akademik memakai model ini setiap
hari, satu siswa maupun massal melalui CSV.

Jawaban atas permasalahan institusi: **dropout di Jaya Jaya Institut dapat
dideteksi sejak dini dan dicegah dengan intervensi yang tepat sasaran** —
dimulai dari pemantauan tunggakan uang kuliah dan hasil semester pertama,
dengan model sebagai alat prioritas dan dashboard sebagai alat monitoring.

## Action Items

- **Intervensi finansial segera:** hubungi 528 siswa yang uang kuliahnya
  menunggak (dropout 86,6%) — tawarkan skema cicilan, keringanan, atau
  informasi beasiswa sebelum semester berakhir.
- **Pendampingan akademik semester 1:** beri tutor/mentoring intensif kepada
  718 siswa yang tidak lulus satu pun mata kuliah di semester pertama (dropout
  79,4%); jangan tunggu sampai semester 2.
- **Program bimbingan berbasis skor risiko:** jalankan program bimbingan
  memakai daftar prioritas dari prototype (ambang 0,65; sekitar 24,1% siswa)
  dan mulai dari 10% siswa dengan skor tertinggi (precision@10% = 1,00).
- **Perluas akses beasiswa:** siswa tanpa beasiswa dropout 38,7% berbanding
  penerima beasiswa 12,2% — pertimbangkan beasiswa parsial atau bantuan biaya
  bagi siswa berisiko yang memenuhi syarat.
- **Perhatian khusus kelompok rentan:** mahasiswa malam (42,9%), pendaftar
  usia 26–30 tahun (59,8%), dan program studi Ekuinokultur (55,3%) serta
  Teknik Informatika (54,1%) — sesuaikan jadwal bimbingan dan dukungan dengan
  kondisi mereka.
- **Monitoring berkala:** tinjau dashboard setiap awal semester; pantau
  pergeseran distribusi data (drift) dan selisih false positive antar kelompok
  (gender, beasiswa) sebelum model dipakai untuk keputusan yang berdampak besar.
- **Evaluasi program:** ukur apakah siswa yang didampingi benar-benar lebih
  jarang dropout dibanding kelompok pembanding, lalu sesuaikan ambang dan
  kapasitas bimbingan berdasarkan hasil tersebut.

## Struktur folder submission

```
submission/
├── model/
│   └── dropout_model.pkl              # model final (pipeline sklearn, 36 fitur)
├── notebook.ipynb                     # seluruh proses data science (33 sel, 0 error)
├── app.py                             # prototype Streamlit
├── README.md                          # dokumen ini
├── ahmadfajar_permadi-dashboard.png   # screenshot dashboard Metabase (17 kartu)
├── ahmadfajar_permadi-video.mp4       # video penjelasan (4 mnt 34 dtk)
├── metabase.db.mv.db                  # database aplikasi Metabase (dashboard)
└── requirements.txt                   # dependensi ter-pin
```

## Video

Video penjelasan singkat (4 menit 34 detik, di bawah batas 5 menit) disertakan
sebagai `ahmadfajar_permadi-video.mp4`, menjelaskan masalah, faktor utama,
model, dashboard, dan kesimpulan.

## Catatan

- Prediksi bersifat pendukung keputusan, bukan vonis — keputusan akhir tetap di
  tangan manusia. Model tidak menggantikan penilaian dosen atau wali.
- Dataset dan skenario Jaya Jaya Institut bersifat fiktif (sesuai panduan
  Dicoding); angka dan temuan berlaku untuk dataset ini.
- Seluruh angka dalam dokumen ini memakai penyebut 4.424 siswa, kecuali
  evaluasi model yang memakai data uji n = 885 dan dinyatakan secara eksplisit.
