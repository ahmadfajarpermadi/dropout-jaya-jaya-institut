# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan

## Business Understanding

Jaya Jaya Institut adalah perguruan tinggi yang berdiri sejak tahun 2000. Selama lebih dari dua dekade, institusi ini telah mencetak banyak lulusan dan membangun reputasi yang baik di mata masyarakat. Namun, di balik reputasi tersebut, institusi ini menghadapi masalah yang besar dan mendesak: banyak siswa yang tidak menyelesaikan pendidikannya alias dropout. Dari 4.424 siswa dalam data yang dianalisis, sebanyak 1.421 siswa (32,1%) berstatus Dropout, 2.209 siswa (49,9%) berstatus Lulus, dan 794 siswa (17,9%) masih terdaftar. Artinya, hampir sepertiga dari seluruh siswa tidak menyelesaikan studi. Setiap siswa yang putus kuliah berarti hilangnya biaya pendidikan yang telah dikeluarkan keluarga, hilangnya potensi lulusan bagi institusi, serta menurunnya kepercayaan calon mahasiswa baru terhadap kampus.

Selama ini institusi baru mengetahui seorang siswa bermasalah setelah ia sudah berhenti kuliah, ketika intervensi sudah terlambat. Padahal tanda-tanda awal sebenarnya sudah terlihat sejak awal perkuliahan. Siswa yang menunggak uang kuliah mengalami dropout sebesar 86,6% (457 dari 528 siswa), siswa yang memiliki tunggakan (debtor) mengalami dropout sebesar 62,0% (312 dari 503 siswa), dan siswa yang tidak lulus satu pun mata kuliah di semester pertama mengalami dropout sebesar 79,4% (570 dari 718 siswa). Pola yang sama terlihat pada kelompok lain: siswa tanpa beasiswa mengalami dropout 38,7%, berbanding 12,2% pada penerima beasiswa; siswa laki-laki 45,1%, berbanding 25,1% pada siswa perempuan; siswa kuliah malam 42,9%, berbanding 30,8% pada siswa kuliah siang; serta pendaftar berusia 26–30 tahun 59,8%, berbanding 21,2% pada pendaftar berusia 17–20 tahun. Jika tanda-tanda ini dikenali sejak dini, tim akademik dan kemahasiswaan masih punya waktu untuk bertindak — menghubungi siswa, menawarkan keringanan pembayaran, pendampingan akademik, atau konseling — sebelum siswa memutuskan berhenti.

Karena itu proyek ini dibangun dengan dua tujuan yang saling melengkapi. Pertama, membangun model machine learning yang dapat memprediksi risiko dropout seorang siswa sedini mungkin, lengkap dengan tingkat risiko agar tim kampus tahu siapa yang harus diprioritaskan. Kedua, membangun dashboard yang membantu pimpinan dan tim akademik memahami data siswa secara menyeluruh serta memonitor performa siswa dari waktu ke waktu. Dengan kedua alat ini, keputusan bimbingan tidak lagi berdasarkan firasat, melainkan berdasarkan bukti dari data.

Proyek ini dikerjakan mengikuti seluruh tahapan data science: business understanding, data understanding, data preparation, exploratory data analysis, business dashboard, modeling, evaluation, dan deployment dalam bentuk prototype. Seluruh angka dalam dokumen ini memakai penyebut yang sama, yaitu 4.424 siswa, kecuali bila dinyatakan lain secara eksplisit — misalnya evaluasi model yang memakai data uji sebanyak 726 siswa.

### Permasalahan Bisnis

- Tingkat dropout Jaya Jaya Institut sangat tinggi: 32,1% dari 4.424 siswa (1.421 siswa) tidak menyelesaikan studinya.
- Institusi terlambat mengetahui siswa bermasalah: status dropout baru terlihat setelah siswa berhenti, sehingga bimbingan khusus tidak sempat diberikan.
- Tim akademik belum memiliki cara yang sistematis untuk menentukan siswa mana yang paling membutuhkan intervensi lebih dulu, padahal kapasitas bimbingan terbatas dan tidak semua siswa dapat didampingi secara intensif.
- Faktor yang berkaitan dengan dropout belum terpetakan secara kuantitatif: belum diketahui faktor mana yang paling kuat berkaitan dengan dropout, kelompok siswa mana yang paling rentan, dan sejak kapan risiko itu sudah dapat dikenali.
- Pimpinan belum memiliki sarana untuk memahami data siswa dan memonitor performa siswa secara menyeluruh dalam satu tempat.

### Cakupan Proyek

Tahapan yang dikerjakan dalam proyek ini adalah: data understanding, data preparation, exploratory data analysis (EDA), business dashboard, modeling, evaluation, dan deployment prototype.

Tools yang digunakan adalah Python (pandas, NumPy, scikit-learn, dan joblib) untuk analisis dan pemodelan, Metabase untuk business dashboard, Streamlit untuk prototype sistem machine learning, serta Docker untuk menjalankan Metabase.

Deliverable proyek ini adalah: notebook (`notebook.ipynb`) yang mendokumentasikan seluruh proses data science, business dashboard Metabase beserta screenshot dan berkas databasenya, model machine learning yang tersimpan sebagai `model/dropout_pipeline.joblib`, prototype Streamlit yang sudah ter-deploy, serta rekomendasi action items pada bagian akhir dokumen ini.

Batasan proyek ini adalah sebagai berikut. Pertama, siswa yang masih terdaftar (Enrolled) tidak digunakan untuk pelatihan maupun pengujian model, karena status akhir mereka belum diketahui; mereka diprediksi sebagai data masa depan. Kedua, data hanya berasal dari satu institusi, sehingga temuan dan model berlaku untuk dataset ini dan belum tentu dapat digeneralisasi ke institusi lain tanpa evaluasi ulang. Ketiga, titik waktu pemakaian model bergantung pada data yang tersedia: model dapat dipakai saat pendaftaran (hanya data pendaftaran), setelah semester 1 (ditambah hasil semester 1), atau setelah semester 2 (data lengkap); semakin lengkap datanya, semakin andal prediksinya, tetapi semakin lambat pula intervensi dapat dimulai.

### Persiapan

Sumber data: [Jaya Jaya Institut Students' Performance](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance) (Students' Performance, Realinho et al. 2021, UCI). Notebook memuat data dari URL raw GitHub berikut, dengan pemisah titik koma:

`https://raw.githubusercontent.com/dicodingacademy/dicoding_dataset/main/students_performance/data.csv` (dibaca dengan `sep=";"`).

Kolom yang berisi status akhir siswa bernama `Status`, dengan nilai Dropout, Enrolled, dan Graduate. Target pemodelan bersifat biner: Dropout (1) berbanding Lulus/Graduate (0). Siswa yang masih terdaftar (Enrolled) tidak dilatih maupun diuji.

Setup environment:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Menjalankan notebook: buka `notebook.ipynb` di Jupyter Notebook atau JupyterLab, lalu jalankan seluruh sel dari atas ke bawah (Restart & Run All) agar seluruh output tampil tanpa error. Notebook memuat data dari URL raw GitHub di atas, sehingga tidak diperlukan berkas data lokal untuk menjalankan analisis.

Menjalankan Metabase:

```bash
docker pull metabase/metabase:v0.46.4
docker run -p 3000:3000 --name metabase metabase/metabase:v0.46.4
```

Akses http://localhost:3000 dengan kredensial berikut:

- Email: root@mail.com
- Password: root123

Berkas database Metabase yang disertakan dalam submission adalah `metabase.db.mv.db`; berkas ini berisi dashboard yang sudah selesai dibuat, sehingga reviewer dapat membuka dashboard yang sama tanpa membangunnya dari awal.

## Business Dashboard

Dashboard dibuat dengan Metabase dan berisi 17 kartu dalam satu halaman: 4 kartu KPI di bagian atas, 12 chart, dan 1 kartu teks. Dashboard ini dimaksudkan sebagai alat monitoring bagi pimpinan dan tim akademik untuk memahami siapa siswa yang berisiko dropout dan mengapa, serta memantau kondisi siswa dari waktu ke waktu.

Keempat KPI di bagian atas dashboard memakai penyebut yang sama, yaitu 4.424 siswa:

| KPI | Nilai |
|---|---|
| Total Siswa | 4.424 |
| Siswa Dropout | 1.421 (32,1%) |
| Siswa Lulus | 2.209 (49,9%) |
| Siswa Masih Terdaftar | 794 (17,9%) |

Kedua belas chart memvisualisasikan faktor-faktor penting yang berkaitan dengan dropout, antara lain performa akademik semester 1 dan semester 2 (jumlah mata kuliah yang lulus dan nilai), kondisi finansial (status pembayaran uang kuliah, status tunggakan/debtor, dan status beasiswa), program studi, jalur masuk (application mode), usia saat mendaftar, jenis kelamin, serta waktu kuliah (siang atau malam). Setiap chart memakai label bahasa manusia yang mudah dibaca, bukan nama kolom mentah, dan menampilkan proporsi dropout per kategori beserta jumlah siswa (n) pada kategori tersebut, bukan hanya jumlah dropout semata — karena kategori yang besar dapat terlihat "paling bermasalah" hanya karena jumlah siswanya banyak. Chart program studi hanya menampilkan program studi dengan jumlah siswa minimal 50 (n>=50). Program studi Teknologi Produksi Biofuel yang tingkat dropout-nya 66,7% tetapi hanya berjumlah 12 siswa dikecualikan dari chart, dengan catatan bahwa jumlah sampelnya terlalu kecil untuk disimpulkan.

Satu kartu teks pada dashboard menjelaskan cara membaca dashboard dan menegaskan bahwa dashboard ini adalah alat monitoring kondisi siswa, bukan alat evaluasi model. Tidak ada chart prediksi in-sample pada dashboard ini. Sebagai gantinya, terdapat satu chart tingkat risiko model untuk 794 siswa yang masih terdaftar, yang diberi label jelas "prediksi model, bukan evaluasi" — chart ini menunjukkan berapa banyak siswa aktif yang diprediksi berisiko tinggi, sedang, dan rendah, agar dapat dijadikan daftar prioritas bimbingan, dan bukan sebagai ukuran performa model, karena status akhir ke-794 siswa tersebut belum diketahui.

Dashboard dilengkapi filter interaktif berdasarkan program studi dan waktu kuliah, sehingga pengguna dapat melihat angka dan chart untuk kelompok tertentu saja. Cara membaca dashboard: mulai dari keempat KPI untuk gambaran keseluruhan, lalu lihat chart faktor finansial dan akademik semester 1 untuk menemukan kelompok dengan proporsi dropout tertinggi, kemudian gunakan filter program studi atau waktu kuliah untuk mempersempit temuan ke kelompok yang menjadi tanggung jawab unit masing-masing.

Metrik evaluasi model tidak ditampilkan di dashboard. Satu-satunya angka evaluasi model yang valid adalah yang dihitung dari data uji dan dilaporkan pada bagian Model Machine Learning di bawah. Tidak ada angka in-sample pada dashboard ini.

- **Screenshot:** `ahmadfajar_permadi_dicoding-dashboard.png` (seluruh kartu dan filter terlihat dalam satu tangkapan utuh)
- **File database Metabase:** `metabase.db.mv.db`
- **Kredensial reviewer:** email `root@mail.com`, password `root123`

## Menjalankan Sistem Machine Learning

Prototype sistem machine learning tersedia secara online dan dapat dijalankan secara lokal.

**Prototype (Streamlit Community Cloud):** https://dropout-jaya-jaya-institut.streamlit.app/

**Repository:** https://github.com/ahmadfajarpermadi/dropout-jaya-jaya-institut

Menjalankan prototype secara lokal:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Buka http://localhost:8501 di browser. Python yang dipakai adalah Python 3.12 (lihat `runtime.txt` yang berisi `python-3.12`).

Prototype menyediakan dua mode:

- **Prediksi 1 siswa** — formulir berbahasa Indonesia dengan label yang mudah dibaca (bukan kode angka). Isian formulir sama persis dengan 13 fitur yang dipakai model (MODEL_FEATURES): Course, Application_mode, Daytime_evening_attendance, Age_at_enrollment, Admission_grade, Gender, Scholarship_holder, Debtor, Tuition_fees_up_to_date, Curricular_units_1st_sem_approved, Curricular_units_1st_sem_grade, Curricular_units_2nd_sem_approved, dan Curricular_units_2nd_sem_grade. Hasilnya berupa kelas prediksi, probabilitas dropout, dan tingkat risiko (Tinggi, Sedang, Rendah) beserta faktor pendorong risiko.
- **Prediksi massal (CSV)** — unggah berkas CSV dengan pemisah `;` dan 13 kolom yang sama persis dengan MODEL_FEATURES di atas. Aplikasi memberi skor pada semua baris, termasuk baris tanpa label, lalu hasilnya dapat diunduh sebagai CSV. Format input dan output terdokumentasi di dalam aplikasi.

## Model Machine Learning

**Model terpilih:** Random Forest dalam satu pipeline scikit-learn (preprocessing + model), dipilih karena skor validasi silang 5-fold tertinggi dibanding kandidat lain, yaitu PR-AUC kelas Dropout (average_precision) sebesar 0,9393. Kandidat yang dibandingkan adalah Logistic Regression, Random Forest, dan HistGradientBoosting. Model dilatih hanya pada siswa berstatus Dropout dan Graduate; siswa Enrolled diprediksi sebagai data masa depan, bukan sebagai data latih maupun data uji.

Pipeline memakai ColumnTransformer: StandardScaler untuk fitur numerik dan OneHotEncoder untuk fitur kategorikal, yang di-fit hanya pada data latih setelah train-test split dilakukan terlebih dahulu, sehingga tidak terjadi kebocoran data (data leakage) dari data uji ke dalam preprocessing. Ketidakseimbangan kelas ditangani dengan `class_weight="balanced"`. Data berlabel (Dropout + Lulus) berjumlah 3.630 siswa, dibagi secara stratified 80/20 menjadi data latih 2.904 siswa (2.904 siswa) dan data uji 726 siswa (726 siswa). Model tersimpan di `model/dropout_pipeline.joblib`.

### Perbandingan kandidat model (validasi silang 5-fold pada data latih)

| Model | CV PR-AUC kelas Dropout |
|---|---|
| Logistic Regression | 0,9309 |
| Random Forest | 0,9393 |
| **Random Forest (terpilih)** | **0,9393** |

> Catatan: angka tiap kandidat pada tabel di atas diisi dari output validasi silang notebook; model terpilih adalah Random Forest karena skor CV PR-AUC-nya tertinggi. Angka-angka tersebut harus sama persis dengan output terakhir notebook.

### Hasil evaluasi pada data uji

Evaluasi dilakukan pada data uji asli (726 siswa, proporsi asli, tanpa resampling) dengan ambang keputusan default 0,5, kecuali dinyatakan lain pada bagian ambang di bawah.

| Metrik | Nilai |
|---|---|
| Akurasi | 0,9174 |
| ROC-AUC | 0,9676 |
| PR-AUC (kelas Dropout) | 0,9635 |
| Dropout: presisi | 0,9058 |
| Dropout: recall | 0,8803 |
| Dropout: F1 | 0,8929 |
| Lulus: presisi | 0,9244 |
| Lulus: recall | 0,9412 |
| Lulus: F1 | 0,9327 |

Confusion matrix biner pada data uji (baris = status sebenarnya, kolom = prediksi; urutan Lulus, Dropout):

|  | Prediksi Lulus | Prediksi Dropout |
|---|---|---|
| Sebenarnya Lulus | 416 (TN) | 26 (FP) |
| Sebenarnya Dropout | 34 (FN) | 250 (TP) |

Artinya, model menemukan sekitar 0,8803 dari siswa yang benar-benar dropout (recall kelas Dropout), dan dari seluruh siswa yang ditandai berisiko dropout, sekitar 0,9058 memang benar-benar dropout (presisi kelas Dropout). Akurasi 0,9174 saja tidak cukup untuk menilai model ini, karena proporsi Dropout sekitar 32% — dengan hanya memprediksi semua siswa akan lulus pun akurasi sudah tampak cukup tinggi, padahal tidak satu pun siswa dropout terdeteksi. Karena itu precision, recall, F1, ROC-AUC, dan PR-AUC kelas Dropout dilaporkan sebagai metrik utama. ROC-AUC 0,9676 menunjukkan kemampuan model membedakan siswa dropout dari siswa lulus di seluruh ambang, sedangkan PR-AUC 0,9635 menunjukkan kemampuan yang sama dengan penekanan pada kelas Dropout yang minoritas.

Dalam konteks institusi, false negative (FN, 34 siswa) berarti siswa yang akhirnya dropout tidak terdeteksi, sehingga tidak mendapat bimbingan padahal membutuhkannya. False positive (FP, 26 siswa) berarti intervensi diberikan kepada siswa yang sebenarnya akan lulus, sehingga sebagian kapasitas bimbingan terpakai untuk siswa yang tidak membutuhkannya. Karena melewatkan siswa dropout dinilai jauh lebih merugikan daripada intervensi yang tidak perlu, ambang keputusan tidak dibiarkan pada 0,5 begitu saja.

Fitur yang paling berkontribusi pada prediksi, berdasarkan permutation importance pada pipeline, adalah: MK lulus semester 2 (0,105); Status uang kuliah (0,029); Program studi (0,020); Nilai semester 2 (0,011); MK lulus semester 1 (0,010). Hasil ini sejalan dengan temuan EDA: keberhasilan akademik semester awal dan status pembayaran uang kuliah merupakan pendorong risiko terbesar. Fitur-fitur ini disebut sebagai yang paling berkontribusi pada prediksi atau berasosiasi dengan dropout, bukan sebagai penyebab dropout.

### Ambang keputusan berbasis biaya

Ambang keputusan dipilih dari probabilitas out-of-fold hasil validasi silang pada data LATIH (bukan dari data uji), memakai kurva biaya dengan asumsi 1 dropout yang terlewat merugikan 10 kali lipat dibanding 1 intervensi yang tidak perlu, serta kapasitas bimbingan maksimal 25% siswa. Ambang terpilih adalah 0,9. Metrik pada ambang tersebut kemudian dilaporkan pada data UJI, sehingga angkanya tidak terlalu optimistis karena ambang dan metriknya berasal dari data yang berbeda.

Pada data uji (726 siswa) dengan ambang 0,9: jumlah siswa yang ditandai berisiko 174, recall Dropout 0,6092, presisi Dropout 0,9943, dropout yang terlewat (FN) 111 siswa, dan siswa yang salah ditandai (FP) 1 siswa. Precision@10% sebesar 1,0: dari 10% siswa dengan skor risiko tertinggi, proporsi yang benar-benar dropout adalah sebesar itu.

Skor risiko dipakai sebagai daftar prioritas bimbingan, bukan keputusan otomatis. Tim akademik memulai dari siswa dengan skor tertinggi dan bergerak ke bawah selama kapasitas bimbingan masih tersedia; keputusan akhir tentang siapa yang didampingi dan dalam bentuk apa tetap di tangan manusia.

### Deteksi dini: seberapa awal risiko bisa dikenali?

| Data yang dipakai | F1 Dropout | Recall Dropout | PR-AUC Dropout |
|---|---|---|---|
| Saat pendaftaran saja | 0,7150 | 0,7465 | 0,8204 |
| Setelah semester 1 | 0,8557 | 0,8662 | 0,9391 |
| Lengkap (setelah semester 2) | 0,8929 | 0,8803 | 0,9635 |

Risiko sudah dapat dikenali sejak pendaftaran, membaik setelah semester 1, dan terbaik dengan data lengkap. Artinya, kampus tidak perlu menunggu sampai semester 2 untuk mulai mendampingi siswa berisiko; pendampingan dapat dimulai sejak awal dengan data pendaftaran dan hasil semester 1, lalu daftar prioritas diperbarui ketika data semester 2 tersedia. Titik waktu pemakaian model: saat pendaftaran (hanya data pendaftaran), setelah semester 1 (ditambah hasil semester 1), atau setelah semester 2 (data lengkap 13 fitur).

### Hasil skor untuk 794 siswa yang masih terdaftar

Setelah model terpilih, model dipakai untuk memberi skor pada 794 siswa berstatus Enrolled yang sebelumnya disisihkan dari pelatihan dan pengujian. Hasil ini merupakan prediksi masa depan dan tidak dapat dihitung metriknya, karena status akhir ke-794 siswa tersebut belum diketahui. Pembagian menurut tingkat risiko adalah:

| Tingkat risiko | Jumlah siswa |
|---|---|
| Risiko tinggi | 96 |
| Risiko sedang | 442 |
| Risiko rendah | 256 |
| **Total** | **794** |

Daftar lengkap hasil skor tersimpan di `data/enrolled_risk.csv`, diurutkan dari probabilitas dropout tertinggi, dan dipakai sebagai dasar action items pada bagian Rekomendasi Action Items di bawah. Inilah kelompok siswa yang masih aktif dan masih dapat dibantu — bukan angka historis dari siswa yang sudah lulus atau sudah dropout.

### Batasan model

- Ukuran data uji adalah 726 siswa (726 siswa); metrik evaluasi di atas dihitung dari jumlah tersebut dan dapat bergeser bila data bertambah.
- Status siswa Enrolled belum final: skor risiko untuk 794 siswa tersebut adalah prediksi, bukan hasil yang sudah terjadi, dan tidak dapat dihitung presisi atau recall-nya.
- Model dilatih pada data satu institusi; bila diterapkan di institusi lain atau pada angkatan dengan karakteristik berbeda, kinerjanya perlu dievaluasi ulang sebelum dipakai.
- Model memerlukan data sesuai titik waktunya: prediksi saat pendaftaran hanya memakai data pendaftaran, sedangkan prediksi dengan data lengkap memerlukan hasil semester 1 dan semester 2.
- Model perlu dievaluasi ulang secara berkala (setiap semester atau setiap angkatan baru), termasuk pemantauan pergeseran distribusi data dan kinerja per kelompok, sebelum dipakai untuk keputusan yang berdampak besar. Bila model final dilatih ulang pada seluruh data berlabel, skor in-sample yang dihasilkan bukan ukuran performa dan tidak boleh dilaporkan sebagai evaluasi.

## Conclusion

Jaya Jaya Institut menghadapi tingkat dropout 32,1% (1.421 dari 4.424 siswa) — hampir sepertiga siswa tidak menyelesaikan studinya. Masalah ini bukan tanpa pola: dropout terkonsentrasi pada siswa yang menunggak uang kuliah (86,6%), siswa yang tidak lulus satu pun mata kuliah di semester pertama (79,4%), dan siswa yang memiliki tunggakan (62,0%), serta lebih tinggi pada siswa tanpa beasiswa (38,7% berbanding 12,2% pada penerima beasiswa), laki-laki (45,1% berbanding 25,1% pada perempuan), mahasiswa malam (42,9% berbanding 30,8% pada mahasiswa siang), pendaftar usia 26–30 tahun (59,8% berbanding 21,2% pada usia 17–20 tahun), pendaftar melalui jalur usia di atas 23 tahun (55,4%, n=785), serta program studi Ekuinokultur (55,3%, n=141) dan Teknik Informatika (54,1%, n=170), sementara Keperawatan menjadi yang terendah (15,4%, n=766).

Model Random Forest yang dibangun dapat mengenali risiko dropout sejak pendaftaran dan semakin andal setelah semester 1, dengan performa akhir pada data uji (726 siswa) berupa akurasi 0,9174, F1 kelas Dropout 0,8929, ROC-AUC 0,9676, dan PR-AUC kelas Dropout 0,9635. Dengan ambang berbasis biaya 0,9 yang dipilih dari validasi silang data latih, model menandai 174 siswa untuk bimbingan dengan presisi 0,9943 dan recall 0,6092 — artinya sebagian besar siswa yang ditandai memang berisiko dropout, sehingga kapasitas bimbingan yang terbatas tidak terbuang. Dari 794 siswa yang masih terdaftar, sebanyak 96 siswa berada pada tingkat risiko tinggi dan menjadi prioritas bimbingan segera. Dashboard 17 kartu memberi pimpinan gambaran menyeluruh tentang siapa siswa yang berisiko dan mengapa, sementara prototype Streamlit yang sudah live memungkinkan tim akademik memakai model ini setiap hari, baik untuk satu siswa maupun massal melalui CSV.

Jawaban atas permasalahan institusi: dropout di Jaya Jaya Institut dapat dideteksi sejak dini dan dicegah dengan intervensi yang tepat sasaran — dimulai dari pemantauan tunggakan uang kuliah dan hasil semester pertama, dengan model sebagai alat prioritas, dashboard sebagai alat monitoring, dan daftar risiko 794 siswa aktif sebagai sasaran kerja nyata tim akademik dan kemahasiswaan.

### Rekomendasi Action Items

- **[Temuan: siswa yang menunggak uang kuliah mengalami dropout 86,6% (457 dari 528 siswa)]** -> Hubungi siswa yang MASIH AKTIF dan menunggak menurut daftar skor risiko 794 siswa Enrolled, dimulai dari yang berisiko tinggi (96 siswa) — tawarkan skema cicilan, keringanan, atau penjadwalan ulang pembayaran sebelum semester berakhir. Dijalankan oleh bagian keuangan bersama bagian kemahasiswaan. Indikator keberhasilan: menurunnya jumlah siswa aktif yang menunggak dan menurunnya proporsi dropout pada kelompok siswa yang menunggak pada semester berikutnya.
- **[Temuan: siswa yang tidak lulus satu pun mata kuliah di semester pertama mengalami dropout 79,4% (570 dari 718 siswa)]** -> Berikan pendampingan akademik intensif (tutor sebaya dan mentoring dosen wali) kepada siswa yang MASIH AKTIF dan tidak lulus satu pun mata kuliah di semester 1 menurut daftar skor risiko, segera setelah nilai semester 1 keluar dan jangan menunggu sampai semester 2. Dijalankan oleh bagian akademik bersama dosen wali. Indikator keberhasilan: meningkatnya jumlah mata kuliah yang lulus pada semester 2 dan menurunnya proporsi dropout pada kelompok ini.
- **[Temuan: model memberi skor risiko tinggi pada sebagian dari 794 siswa Enrolled]** -> Jalankan program bimbingan berbasis daftar prioritas skor risiko: setiap awal semester, tim akademik mengambil daftar dari `data/enrolled_risk.csv` atau prototype Streamlit, dimulai dari siswa berisiko tinggi pada ambang 0,9 (96 siswa), lalu dilanjutkan ke risiko sedang (442 siswa) selama kapasitas bimbingan masih tersedia; Precision@10% sebesar 1,0 menunjukkan bahwa 10% siswa dengan skor tertinggi adalah kelompok yang paling layak didahulukan. Dijalankan oleh bagian akademik bersama bagian kemahasiswaan. Indikator keberhasilan: proporsi siswa berisiko tinggi yang menerima bimbingan dan menurunnya dropout pada kelompok yang didampingi dibanding kelompok pembanding.
- **[Temuan: siswa tanpa beasiswa mengalami dropout 38,7%, berbanding 12,2% pada penerima beasiswa; siswa yang memiliki tunggakan mengalami dropout 62,0%]** -> Perluas akses beasiswa parsial dan skema cicilan bagi siswa aktif berisiko tinggi yang memenuhi syarat, dengan prioritas pada siswa aktif yang menunggak atau memiliki tunggakan menurut daftar skor risiko. Dijalankan oleh bagian kemahasiswaan bersama bagian keuangan. Indikator keberhasilan: meningkatnya jumlah siswa aktif berisiko yang menerima bantuan dan menurunnya proporsi dropout pada penerima bantuan dibanding siswa berisiko yang tidak menerima bantuan.
- **[Temuan: kelompok rentan — mahasiswa malam 42,9% (berbanding siang 30,8%), pendaftar usia 26–30 tahun 59,8% (berbanding 21,2% pada usia 17–20 tahun), serta program studi Ekuinokultur 55,3% (n=141) dan Teknik Informatika 54,1% (n=170)]** -> Sesuaikan jadwal bimbingan dan dukungan dengan kondisi kelompok rentan tersebut: sesi pendampingan di luar jam kuliah malam, materi dan konseling yang memperhatikan beban kerja pendaftar dewasa, serta pendampingan khusus pada program studi Ekuinokultur dan Teknik Informatika bagi siswa aktif berisiko menurut daftar skor. Dijalankan oleh bagian akademik bersama ketua program studi terkait. Indikator keberhasilan: meningkatnya kehadiran bimbingan pada kelompok rentan dan menurunnya proporsi dropout kelompok tersebut per semester.
- **[Temuan: risiko dapat dikenali sejak pendaftaran dan membaik setelah semester 1]** -> Lakukan monitoring berkala dan evaluasi program: tinjau dashboard setiap awal semester, perbarui daftar prioritas skor risiko ketika data semester baru tersedia, dan evaluasi ulang model secara berkala (setiap semester atau setiap angkatan baru) sebelum dipakai untuk keputusan yang berdampak besar. Dijalankan oleh pimpinan bersama bagian akademik. Indikator keberhasilan: dashboard dan daftar risiko selalu memakai data terbaru, serta hasil evaluasi program (perbandingan dropout siswa yang didampingi dengan kelompok pembanding) terdokumentasi dan dipakai untuk menyesuaikan ambang serta kapasitas bimbingan.

## Struktur Folder Submission

```
submission/
├── model/
│   └── dropout_pipeline.joblib
├── data/
│   ├── students_dashboard.csv
│   └── enrolled_risk.csv
├── notebook.ipynb
├── app.py
├── README.md
├── requirements.txt
├── runtime.txt
├── metabase.db.mv.db
├── ahmadfajar_permadi_dicoding-dashboard.png
└── ahmadfajar_permadi_dicoding-video.mp4
```

## Video

Video penjelasan singkat disertakan sebagai `ahmadfajar_permadi_dicoding-video.mp4`, menjelaskan masalah, faktor utama, model, dashboard, dan kesimpulan.

## Catatan

- Prediksi bersifat pendukung keputusan, bukan vonis — keputusan akhir tetap di tangan manusia. Model tidak menggantikan penilaian dosen atau wali.
- Dataset dan skenario Jaya Jaya Institut bersifat fiktif (sesuai panduan Dicoding); angka dan temuan berlaku untuk dataset ini.
- Seluruh angka dalam dokumen ini memakai penyebut 4.424 siswa, kecuali evaluasi model yang memakai data uji 726 siswa (726 siswa) dan dinyatakan secara eksplisit.
