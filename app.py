"""Prediksi Dropout Siswa — Jaya Jaya Institut.
Aplikasi Streamlit untuk Submission Akhir Dicoding 590 (Machine Learning Terapan).
Model: pipeline scikit-learn (OneHotEncoder + HistGradientBoosting, class_weight balanced),
dipilih dari CV macro-F1. Target 3 kelas: Dropout / Enrolled / Graduate.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model" / "dropout_model.pkl"
CLASSES = ["Dropout", "Enrolled", "Graduate"]
CLASS_LABEL = {"Dropout": "Dropout (putus kuliah)",
               "Enrolled": "Masih terdaftar",
               "Graduate": "Lulus"}
RISK_THRESHOLD_HIGH = 0.65   # ambang biaya terpilih (lihat README)
RISK_THRESHOLD_MID = 0.30

# ---------------------------------------------------------------- fitur model
FEATURES = [
    "Marital_status", "Application_mode", "Application_order", "Course",
    "Daytime_evening_attendance", "Previous_qualification",
    "Previous_qualification_grade", "Nacionality", "Mothers_qualification",
    "Fathers_qualification", "Mothers_occupation", "Fathers_occupation",
    "Admission_grade", "Displaced", "Educational_special_needs", "Debtor",
    "Tuition_fees_up_to_date", "Gender", "Scholarship_holder",
    "Age_at_enrollment", "International",
    "Curricular_units_1st_sem_credited", "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_evaluations", "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_1st_sem_without_evaluations",
    "Curricular_units_2nd_sem_credited", "Curricular_units_2nd_sem_enrolled",
    "Curricular_units_2nd_sem_evaluations", "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
    "Curricular_units_2nd_sem_without_evaluations",
    "Unemployment_rate", "Inflation_rate", "GDP",
]

# ------------------------------------------------------- label manusia -> kode
MARITAL = {1: "Lajang", 2: "Menikah", 3: "Duda/janda (pasangan meninggal)",
           4: "Cerai", 5: "Serikat fakto", 6: "Berpisah secara hukum"}
APP_MODE = {
    1: "Fase 1 - umum", 17: "Fase 2 - umum", 18: "Fase 3 - umum",
    2: "Ordonansi 612/93", 5: "Fase 1 - khusus (Azores)",
    16: "Fase 1 - khusus (Madeira)", 7: "Pemegang gelar lain",
    10: "Ordonansi 854-B/99", 15: "Mahasiswa internasional",
    26: "Ordonansi 533-A/99 (b2)", 27: "Ordonansi 533-A/99 (b3)",
    39: "Usia > 23 tahun", 42: "Transfer", 43: "Pindah jurusan",
    44: "Diploma spesialisasi teknologi", 51: "Pindah institusi/jurusan",
    53: "Diploma siklus pendek",
    57: "Pindah institusi/jurusan (internasional)"}
COURSE = {
    33: "Teknologi Produksi Biofuel", 171: "Animasi & Desain Multimedia",
    8014: "Pekerjaan Sosial (malam)", 9003: "Agronomi",
    9070: "Desain Komunikasi", 9085: "Keperawatan Hewan",
    9119: "Teknik Informatika", 9130: "Ekuinokultur", 9147: "Manajemen",
    9238: "Pekerjaan Sosial", 9254: "Pariwisata", 9500: "Keperawatan",
    9556: "Kebersihan Mulut", 9670: "Manajemen Iklan & Pemasaran",
    9773: "Jurnalisme & Komunikasi", 9853: "Pendidikan Dasar",
    9991: "Manajemen (malam)"}
DAYTIME = {1: "Siang (daytime)", 0: "Malam (evening)"}
PREV_QUAL = {
    1: "Pendidikan menengah", 2: "S1 (bachelor)", 3: "S1 (degree)",
    4: "S2 (master)", 5: "S3 (doktor)", 6: "Sedang kuliah (frekuensi PT)",
    9: "Kelas 12 - belum selesai", 10: "Kelas 11 - belum selesai",
    12: "Lainnya - kelas 11", 14: "Kelas 10", 15: "Kelas 10 - belum selesai",
    19: "Pendidikan dasar", 38: "Pendidikan dasar siklus 3",
    39: "Kursus teknikal-profesional", 40: "Kelas 7 (lama)",
    42: "Kursus teknikal tinggi profesional", 43: "S1 (siklus 1)"}
NACIONALITY = {
    1: "Portugal", 2: "Jerman", 6: "Spanyol", 11: "Italia", 13: "Belanda",
    14: "Inggris", 17: "Lituania", 21: "Angola", 22: "Tanjung Verde",
    24: "Guinea", 25: "Mozambik", 26: "Sao Tome & Principe", 32: "Turki",
    41: "Brasil", 62: "Rumania", 100: "Moldova", 101: "Meksiko",
    103: "Ukraina", 105: "Rusia", 108: "Kuba", 109: "Kolombia"}
PARENT_QUAL = {
    1: "Menengah - kelas 12", 2: "S1 (bachelor)", 3: "S1 (degree)",
    4: "S2 (master)", 5: "S3 (doktor)", 6: "Sedang kuliah (frekuensi PT)",
    9: "Kelas 12 - belum selesai", 10: "Kelas 11 - belum selesai",
    11: "Kelas 7 (lama)", 12: "Lainnya - kelas 11", 14: "Kelas 10",
    18: "Kursus perdagangan umum", 19: "Pendidikan dasar siklus 3",
    22: "Kursus teknikal-profesional", 26: "Kelas 7",
    27: "Siklus 2 SMA umum", 29: "Kelas 9 - belum selesai", 30: "Kelas 8",
    34: "Tidak diketahui", 35: "Tidak bisa baca tulis",
    36: "Bisa baca, tanpa kelas 4", 37: "Pendidikan dasar siklus 1",
    38: "Pendidikan dasar siklus 2", 39: "Kursus spesialisasi teknologi",
    40: "S1 (siklus 1)", 41: "Kursus studi tinggi khusus",
    42: "Kursus teknikal tinggi profesional", 43: "S1 (degree)",
    44: "S2 (siklus 2)"}
OCCUPATION = {
    0: "Pelajar", 1: "Pejabat legislatif/eksekutif & direktur",
    2: "Spesialis intelektual & ilmiah", 3: "Teknisi & profesi menengah",
    4: "Staf administrasi", 5: "Layanan personal, keamanan & penjual",
    6: "Petani & pekerja terampil pertanian/perikanan/kehutanan",
    7: "Pekerja terampil industri, konstruksi & kerajinan",
    8: "Operator mesin & perakit", 9: "Pekerja tidak terampil",
    10: "Profesi angkatan bersenjata", 90: "Situasi lain", 99: "(kosong)",
    101: "Perwira angkatan bersenjata", 102: "Sersan angkatan bersenjata",
    103: "Personel angkatan bersenjata lainnya",
    112: "Direktur layanan administrasi & komersial",
    114: "Direktur hotel, katering, perdagangan & layanan lain",
    121: "Spesialis ilmu fisika, matematika & teknik",
    122: "Tenaga kesehatan", 123: "Guru",
    124: "Teknisi & profesional menengah sains/teknik", 125: "Teknisi TIK",
    131: "Teknisi & profesi menengah sains & teknik",
    132: "Teknisi & profesional menengah kesehatan",
    134: "Teknisi menengah hukum, sosial, olahraga & budaya",
    135: "Profesional TIK",
    141: "Pekerja kantor, sekretaris & operator data",
    143: "Operator data, akuntansi, statistik & keuangan",
    144: "Staf pendukung administrasi lainnya",
    151: "Pekerja layanan personal", 152: "Penjual",
    153: "Pekerja perawatan personal",
    154: "Pekerja layanan perlindungan & keamanan",
    161: "Petani berorientasi pasar & pekerja pertanian terampil",
    163: "Petani, peternak, nelayan & pemburu subsisten",
    171: "Pekerja konstruksi terampil",
    172: "Pekerja logam, mesin & sejenisnya",
    173: "Pekerja percetakan, instrumen presisi & kerajinan",
    174: "Pekerja listrik & elektronik",
    175: "Pekerja pengolahan makanan, kayu, garmen & industri lain",
    181: "Operator pabrik & mesin tetap", 182: "Pekerja perakitan",
    183: "Pengemudi & operator alat bergerak", 191: "Pembersih & pembantu",
    192: "Buruh pertanian, kehutanan & perikanan",
    193: "Buruh pertambangan, konstruksi, manufaktur & transportasi",
    194: "Asisten penyiapan makanan",
    195: "Penjual jalanan & layanan terkait"}
YA_TIDAK = {1: "Ya", 0: "Tidak"}
GENDER = {1: "Laki-laki", 0: "Perempuan"}
TUITION = {1: "Lancar (up to date)", 0: "Menunggak"}
BEASISWA = {1: "Penerima beasiswa", 0: "Bukan penerima beasiswa"}

# ------------------------------------------------- sinyal risiko (dari EDA, n=4.424)
# (kondisi, pesan, angka dropout pada kelompok tersebut)
RISK_SIGNALS = [
    ("tuition", "Uang kuliah menunggak — kelompok ini dropout 86,6% (n=528)."),
    ("approved1_0", "0 mata kuliah lulus semester 1 — kelompok ini dropout 79,4% (n=718)."),
    ("debtor", "Berstatus debtor (punya tunggakan ke kampus) — kelompok ini dropout 62,0%."),
    ("age_26_30", "Usia saat daftar 26–30 tahun — kelompok ini dropout 59,8%."),
    ("male", "Laki-laki — dropout 45,1% vs perempuan 25,1%."),
    ("no_scholarship", "Tanpa beasiswa — dropout 38,7% vs penerima beasiswa 12,2%."),
    ("evening", "Kuliah malam — dropout 42,9%."),
    ("approved2_0", "0 mata kuliah lulus semester 2 — sinyal akademik terkuat kedua."),
    ("low_grade", "Nilai semester 1 rendah (di bawah 10) — risiko akademik meningkat."),
]

TOP_SHAP_GLOBAL = [
    "Mata kuliah lulus semester 2",
    "Tunggakan uang kuliah",
    "Mata kuliah lulus semester 1",
    "Usia saat pendaftaran",
    "Nilai masuk (admission grade)",
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def risk_band(p_dropout: float):
    """Klasifikasi risiko dari probabilitas Dropout."""
    if p_dropout >= RISK_THRESHOLD_HIGH:
        return ("🔴 Risiko Tinggi — perlu bimbingan",
                "error",
                "Segera masukkan ke program bimbingan/pendampingan. "
                "Pada ambang 0,65, dari 100 siswa yang ditandai, sekitar 85 memang dropout "
                "(presisi 84,5% pada data uji).")
    if p_dropout >= RISK_THRESHOLD_MID:
        return ("🟡 Risiko Sedang — pantau",
                "warning",
                "Pantau perkembangan akademik dan finansialnya secara berkala; "
                "tawarkan dukungan sebelum masalah membesar.")
    return ("🟢 Risiko Rendah",
            "success",
            "Tidak ada tanda bahaya kuat saat ini. Tetap pantau seperti siswa lainnya.")


def triggered_signals(row: dict) -> list[str]:
    out = []
    if row["Tuition_fees_up_to_date"] == 0:
        out.append(RISK_SIGNALS[0][1])
    if row["Curricular_units_1st_sem_approved"] == 0:
        out.append(RISK_SIGNALS[1][1])
    if row["Debtor"] == 1:
        out.append(RISK_SIGNALS[2][1])
    if 26 <= row["Age_at_enrollment"] <= 30:
        out.append(RISK_SIGNALS[3][1])
    if row["Gender"] == 1:
        out.append(RISK_SIGNALS[4][1])
    if row["Scholarship_holder"] == 0:
        out.append(RISK_SIGNALS[5][1])
    if row["Daytime_evening_attendance"] == 0:
        out.append(RISK_SIGNALS[6][1])
    if row["Curricular_units_2nd_sem_approved"] == 0:
        out.append(RISK_SIGNALS[7][1])
    if row["Curricular_units_1st_sem_grade"] < 10:
        out.append(RISK_SIGNALS[8][1])
    return out


def predict_df(model, df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES]
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    pred = [classes[i] for i in proba.argmax(axis=1)]
    out = df.copy()
    out["Prediksi"] = [CLASS_LABEL[c] for c in pred]
    for j, c in enumerate(classes):
        out[f"Prob_{c}"] = proba[:, j].round(3)
    out["Probabilitas Dropout"] = out["Prob_Dropout"]
    out["Risiko"] = out["Prob_Dropout"].apply(
        lambda p: risk_band(float(p))[0].split(" — ")[0])
    return out


def sel(label, mapping, key, default_code=None):
    codes = list(mapping.keys())
    labels = [mapping[c] for c in codes]
    idx = codes.index(default_code) if default_code in codes else 0
    choice = st.selectbox(label, labels, index=idx, key=key)
    return codes[labels.index(choice)]


# ------------------------------------------------------------------- halaman
st.set_page_config(page_title="Prediksi Dropout — Jaya Jaya Institut",
                   page_icon="🎓", layout="wide")
st.title("🎓 Prediksi Dropout Siswa — Jaya Jaya Institut")
st.markdown(
    "Aplikasi ini memprediksi status akhir siswa (**Dropout / Masih terdaftar / Lulus**) "
    "dari data pendaftaran, akademik semester 1–2, dan finansial. "
    "Tujuannya satu: **menemukan siswa berisiko putus kuliah sedini mungkin** agar "
    "kampus bisa memberi bimbingan sebelum terlambat. "
    "Prediksi bersifat pendukung keputusan, bukan vonis — keputusan akhir tetap di tangan manusia.")

with st.expander("📊 Kinerja model (data uji, n=885 — dilaporkan apa adanya)"):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Akurasi", "73,1%")
    c2.metric("Macro-F1", "0,682")
    c3.metric("ROC-AUC (OvR)", "0,875")
    c4.metric("PR-AUC Dropout", "0,863")
    st.markdown(
        "**Per kelas (data uji):** Dropout — presisi 0,788, recall 0,708; "
        "Masih terdaftar — presisi 0,426, recall 0,528 (kelas tersulit, paling sering "
        "tertukar dengan Lulus); Lulus — presisi 0,836, recall 0,819.  \n"
        "**Ambang risiko 0,65** dipilih dari analisis biaya: 1 dropout yang terlewat "
        "dianggap 10× lebih mahal daripada 1 intervensi yang tidak perlu, dengan kapasitas "
        "bimbingan maks. 25% siswa. Pada ambang ini 24,1% siswa ditandai, recall dropout "
        "0,634 dan presisi 0,845.  \n"
        "Model: HistGradientBoosting (class_weight balanced) + one-hot encoding, "
        "dipilih dari CV 5-fold macro-F1 (0,727) — bukan dari metrik test. "
        "Data: 4.424 siswa (Lulus 49,9%, Dropout 32,1%, Masih terdaftar 17,9%).")
    st.markdown("**Faktor pendorong terkuat (SHAP global, kelas Dropout):** "
                + "; ".join(f"{i+1}. {f}" for i, f in enumerate(TOP_SHAP_GLOBAL)) + ".")

tab_single, tab_batch = st.tabs(["👤 Prediksi 1 siswa", "📁 Prediksi massal (CSV)"])

# ------------------------------------------------------------ prediksi satuan
with tab_single:
    st.subheader("Formulir data siswa")
    st.caption("Isi semua kolom, lalu tekan **Prediksi**. Nilai awal sudah diisi dengan "
               "nilai yang umum (median data latih) — ubah sesuai data siswa.")
    with st.form("form_siswa"):
        st.markdown("**A. Data diri & pendaftaran**")
        a1, a2, a3 = st.columns(3)
        with a1:
            age = st.number_input("Usia saat pendaftaran", 17, 70, 20)
            gender = sel("Jenis kelamin", GENDER, "gender", 1)
            marital = sel("Status pernikahan", MARITAL, "marital", 1)
            displaced = sel("Pindah domisili (displaced)?", YA_TIDAK, "displaced", 0)
        with a2:
            app_mode = sel("Jalur masuk", APP_MODE, "app_mode", 1)
            app_order = st.number_input("Urutan pilihan (application order)", 1, 9, 1)
            course = sel("Program studi", COURSE, "course", 9119)
            daytime = sel("Waktu kuliah", DAYTIME, "daytime", 1)
        with a3:
            prev_qual = sel("Kualifikasi sebelumnya", PREV_QUAL, "prev_qual", 1)
            prev_grade = st.number_input("Nilai kualifikasi sebelumnya (95–190)",
                                         95.0, 190.0, 133.0, step=0.5)
            adm_grade = st.number_input("Nilai masuk (95–190)",
                                        95.0, 190.0, 127.0, step=0.5)
            nacionality = sel("Kewarganegaraan", NACIONALITY, "nac", 1)
        st.markdown("**B. Latar belakang orang tua**")
        b1, b2 = st.columns(2)
        with b1:
            m_qual = sel("Pendidikan ibu", PARENT_QUAL, "m_qual", 1)
            m_occ = sel("Pekerjaan ibu", OCCUPATION, "m_occ", 5)
        with b2:
            f_qual = sel("Pendidikan ayah", PARENT_QUAL, "f_qual", 1)
            f_occ = sel("Pekerjaan ayah", OCCUPATION, "f_occ", 5)
        special = sel("Berkebutuhan pendidikan khusus?", YA_TIDAK, "special", 0)
        international = sel("Mahasiswa internasional?", YA_TIDAK, "intl", 0)

        st.markdown("**C. Akademik — semester 1**")
        c1, c2, c3 = st.columns(3)
        with c1:
            s1_cred = st.number_input("MK dikreditkan sem 1", 0, 30, 0)
            s1_enr = st.number_input("MK diambil sem 1", 0, 30, 6)
        with c2:
            s1_eval = st.number_input("MK dievaluasi sem 1", 0, 30, 6)
            s1_appr = st.number_input("MK lulus sem 1", 0, 30, 5)
        with c3:
            s1_grade = st.number_input("Rata-rata nilai sem 1 (0–20)", 0.0, 20.0, 12.0, step=0.5)
            s1_noeval = st.number_input("MK tanpa evaluasi sem 1", 0, 30, 0)
        st.markdown("**D. Akademik — semester 2**")
        d1, d2, d3 = st.columns(3)
        with d1:
            s2_cred = st.number_input("MK dikreditkan sem 2", 0, 30, 0)
            s2_enr = st.number_input("MK diambil sem 2", 0, 30, 6)
        with d2:
            s2_eval = st.number_input("MK dievaluasi sem 2", 0, 30, 6)
            s2_appr = st.number_input("MK lulus sem 2", 0, 30, 5)
        with d3:
            s2_grade = st.number_input("Rata-rata nilai sem 2 (0–20)", 0.0, 20.0, 12.0, step=0.5)
            s2_noeval = st.number_input("MK tanpa evaluasi sem 2", 0, 30, 0)
        st.markdown("**E. Finansial**")
        e1, e2, e3 = st.columns(3)
        with e1:
            debtor = sel("Berstatus debtor (punya tunggakan)?", YA_TIDAK, "debtor", 0)
        with e2:
            tuition = sel("Status uang kuliah", TUITION, "tuition", 1)
        with e3:
            scholar = sel("Beasiswa", BEASISWA, "scholar", 0)
        st.markdown("**F. Indikator makroekonomi (tahun pendaftaran)**")
        f1, f2, f3 = st.columns(3)
        with f1:
            unemp = st.number_input("Tingkat pengangguran (%)", 0.0, 30.0, 11.6, step=0.1)
        with f2:
            infl = st.number_input("Tingkat inflasi (%)", -5.0, 10.0, 1.2, step=0.1)
        with f3:
            gdp = st.number_input("Pertumbuhan PDB (%)", -10.0, 10.0, 0.0, step=0.1)

        submitted = st.form_submit_button("🔮 Prediksi", type="primary")

    if submitted:
        row = {
            "Marital_status": marital, "Application_mode": app_mode,
            "Application_order": app_order, "Course": course,
            "Daytime_evening_attendance": daytime,
            "Previous_qualification": prev_qual,
            "Previous_qualification_grade": prev_grade,
            "Nacionality": nacionality, "Mothers_qualification": m_qual,
            "Fathers_qualification": f_qual, "Mothers_occupation": m_occ,
            "Fathers_occupation": f_occ, "Admission_grade": adm_grade,
            "Displaced": displaced, "Educational_special_needs": special,
            "Debtor": debtor, "Tuition_fees_up_to_date": tuition,
            "Gender": gender, "Scholarship_holder": scholar,
            "Age_at_enrollment": age, "International": international,
            "Curricular_units_1st_sem_credited": s1_cred,
            "Curricular_units_1st_sem_enrolled": s1_enr,
            "Curricular_units_1st_sem_evaluations": s1_eval,
            "Curricular_units_1st_sem_approved": s1_appr,
            "Curricular_units_1st_sem_grade": s1_grade,
            "Curricular_units_1st_sem_without_evaluations": s1_noeval,
            "Curricular_units_2nd_sem_credited": s2_cred,
            "Curricular_units_2nd_sem_enrolled": s2_enr,
            "Curricular_units_2nd_sem_evaluations": s2_eval,
            "Curricular_units_2nd_sem_approved": s2_appr,
            "Curricular_units_2nd_sem_grade": s2_grade,
            "Curricular_units_2nd_sem_without_evaluations": s2_noeval,
            "Unemployment_rate": unemp, "Inflation_rate": infl, "GDP": gdp,
        }
        model = load_model()
        result = predict_df(model, pd.DataFrame([row]))
        r = result.iloc[0]
        p_drop = float(r["Prob_Dropout"])
        st.divider()
        st.subheader("Hasil prediksi")
        st.markdown(f"### Prediksi: **{r['Prediksi']}**")
        label, level, note = risk_band(p_drop)
        getattr(st, level)(f"**{label}** — probabilitas dropout {p_drop:.1%}. {note}")
        st.markdown("**Probabilitas tiap kelas:**")
        prob_df = pd.DataFrame({
            "Kelas": ["Dropout", "Masih terdaftar", "Lulus"],
            "Probabilitas": [float(r["Prob_Dropout"]), float(r["Prob_Enrolled"]),
                             float(r["Prob_Graduate"])]})
        st.bar_chart(prob_df.set_index("Kelas"))
        st.caption("Model benar pada 73,1% data uji — perlakukan prediksi sebagai sinyal "
                   "awal, bukan keputusan final.")
        signals = triggered_signals(row)
        st.markdown("**Faktor pendorong risiko pada siswa ini** "
                    "(berdasarkan pola data 4.424 siswa — bukan hitungan SHAP per prediksi):")
        if signals:
            for s in signals:
                st.markdown(f"- ⚠️ {s}")
        else:
            st.markdown("- ✅ Tidak ada sinyal risiko kuat yang terdeteksi dari data yang diisi.")
        st.caption("Faktor pendorong terkuat model secara global: "
                   + ", ".join(TOP_SHAP_GLOBAL) + ".")

# ------------------------------------------------------------- prediksi massal
with tab_batch:
    st.subheader("Skor banyak siswa sekaligus")
    st.markdown(
        "Unggah file CSV dengan **format yang sama seperti `students_data.csv`**: "
        "pemisah kolom **titik koma (`;`)**, 36 kolom fitur dengan nama yang sama "
        "(kolom `Status` boleh ada — akan diabaikan — atau tidak ada). "
        "Hasilnya: prediksi tiap baris + probabilitas ketiga kelas + tingkat risiko, "
        "dapat diunduh kembali sebagai CSV.")
    st.code("Marital_status;Application_mode;Application_order;Course;...\n"
            "1;17;5;171;1;1;122.0;1;19;12;5;9;127.3;1;0;0;1;1;0;20;0;...",
            language="text")
    uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
    if uploaded is not None:
        try:
            df_in = pd.read_csv(uploaded, sep=";")
        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")
            st.stop()
        missing = [c for c in FEATURES if c not in df_in.columns]
        if missing:
            st.error("Kolom berikut tidak ditemukan di file: " + ", ".join(missing))
            st.stop()
        model = load_model()
        with st.spinner("Menghitung prediksi..."):
            out = predict_df(model, df_in)
        st.success(f"Selesai — {len(out)} baris diprediksi.")
        k1, k2, k3 = st.columns(3)
        k1.metric("Diprediksi Dropout", int((out["Prediksi"] == CLASS_LABEL["Dropout"]).sum()))
        k2.metric("Risiko Tinggi (P ≥ 0,65)",
                  int((out["Prob_Dropout"] >= RISK_THRESHOLD_HIGH).sum()))
        k3.metric("Risiko Sedang (0,30–0,65)",
                  int(((out["Prob_Dropout"] >= RISK_THRESHOLD_MID)
                       & (out["Prob_Dropout"] < RISK_THRESHOLD_HIGH)).sum()))
        show_cols = (["Prediksi", "Prob_Dropout", "Prob_Enrolled",
                      "Prob_Graduate", "Risiko"] + FEATURES)
        st.dataframe(out[show_cols], use_container_width=True)
        st.download_button(
            "⬇️ Unduh hasil (CSV)",
            out.to_csv(index=False, sep=";").encode("utf-8"),
            file_name="hasil_prediksi_dropout.csv",
            mime="text/csv")

st.divider()
st.caption("Jaya Jaya Institut — Submission Akhir Dicoding 590 (Machine Learning Terapan). "
           "Dataset: Students' Dropout and Academic Success (UCI, 4.424 siswa). "
           "Model tidak menggantikan penilaian manusia.")
