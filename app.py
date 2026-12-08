"""Prediksi Dropout Siswa — Jaya Jaya Institut.

Prototype Streamlit untuk Submission Akhir Dicoding 590.
Target biner: Dropout (1) vs Lulus/Graduate (0). Siswa berstatus Enrolled
tidak ikut dilatih — status akhirnya belum diketahui, jadi mereka adalah
data yang diprediksi, bukan data latih/uji.

Model dimuat dari model/dropout_pipeline.joblib (Pipeline scikit-learn:
ColumnTransformer + model klasifikasi, pemenang CV). File ini hanya memakai
streamlit, pandas, numpy, dan joblib.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------ konstanta
MODEL_PATH = Path(__file__).parent / "model" / "dropout_pipeline.joblib"

# Ambang risiko tinggi. Nilai angka diisi dari notebook (dipilih dari CV
# data latih, bukan dari data uji) — ganti token di bawah dengan angkanya,
# misalnya 0.65, tanpa tanda kutip.
RISK_THRESHOLD_HIGH = 0.9
RISK_THRESHOLD_MID = 0.30

# Daftar fitur model. HARUS sama persis (nama dan jumlah) dengan fitur
# yang dilatih di notebook — form dan CSV batch memakai daftar ini.
MODEL_FEATURES = [
    "Course",
    "Application_mode",
    "Daytime_evening_attendance",
    "Age_at_enrollment",
    "Admission_grade",
    "Gender",
    "Scholarship_holder",
    "Debtor",
    "Tuition_fees_up_to_date",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
]

# Metrik data uji — token placeholder, diisi dari output notebook.
# JANGAN isi dengan angka karangan; angka final harus sama persis dengan
# evaluasi terakhir notebook pada data uji asli (tanpa resampling).
METRICS = {
    "Akurasi": "0,9174",
    "F1 (Dropout)": "0,8929",
    "ROC-AUC": "0,9676",
    "PR-AUC": "0,9635",
    "Presisi (Dropout)": "0,9058",
    "Recall (Dropout)": "0,8803",
    "F1 (Dropout)": "0,8929",
    "Jumlah data uji": "726",  # nilai yang diharapkan: 726
}
BEST_MODEL = "Random Forest"
BEST_CV_PR_AUC = "0,9393"
TOP_FEATURES = "MK lulus semester 2 (0,105); Status uang kuliah (0,029); Program studi (0,020); Nilai semester 2 (0,011); MK lulus semester 1 (0,010)"
THR_FLAGGED = "174"
THR_RECALL = "0,6092"
THR_PRECISION = "0,9943"
PREC_AT_10 = "1,0"

# ------------------------------------------------------- label manusia -> kode
COURSE = {
    33: "Teknologi Produksi Biofuel",
    171: "Animasi & Desain Multimedia",
    8014: "Pekerjaan Sosial (malam)",
    9003: "Agronomi",
    9070: "Desain Komunikasi",
    9085: "Keperawatan Hewan",
    9119: "Teknik Informatika",
    9130: "Ekuinokultur",
    9147: "Manajemen",
    9238: "Pekerjaan Sosial",
    9254: "Pariwisata",
    9500: "Keperawatan",
    9556: "Kebersihan Mulut",
    9670: "Manajemen Iklan & Pemasaran",
    9773: "Jurnalisme & Komunikasi",
    9853: "Pendidikan Dasar",
    9991: "Manajemen (malam)",
}
APPLICATION_MODE = {
    1: "Fase 1 - umum",
    17: "Fase 2 - umum",
    18: "Fase 3 - umum",
    2: "Ordonansi 612/93",
    5: "Fase 1 - khusus (Azores)",
    16: "Fase 1 - khusus (Madeira)",
    7: "Pemegang gelar lain",
    10: "Ordonansi 854-B/99",
    15: "Mahasiswa internasional",
    26: "Ordonansi 533-A/99 (b2)",
    27: "Ordonansi 533-A/99 (b3)",
    39: "Usia > 23 tahun",
    42: "Transfer",
    43: "Pindah jurusan",
    44: "Diploma spesialisasi teknologi",
    51: "Pindah institusi/jurusan",
    53: "Diploma siklus pendek",
    57: "Pindah institusi/jurusan (internasional)",
}
DAYTIME = {1: "Siang", 0: "Malam"}
GENDER = {1: "Laki-laki", 0: "Perempuan"}
SCHOLARSHIP = {1: "Penerima beasiswa", 0: "Bukan penerima"}
DEBTOR = {1: "Ya (punya tunggakan)", 0: "Tidak"}
TUITION = {1: "Lancar", 0: "Menunggak"}

# Sinyal risiko dari pola dataset (4.424 siswa). Angka kelompoknya adalah
# fakta dataset, bukan hitungan SHAP per prediksi.
RISK_SIGNALS = [
    ("tuition", "Uang kuliah menunggak — kelompok ini dropout 86,6% (n=528)."),
    ("approved1_0", "0 mata kuliah lulus semester 1 — kelompok ini dropout 79,4% (n=718)."),
    ("debtor", "Berstatus debtor (punya tunggakan ke kampus) — kelompok ini dropout 62,0%."),
    ("age_26_30", "Usia saat daftar 26–30 tahun — kelompok ini dropout 59,8%."),
    ("male", "Laki-laki — dropout 45,1% vs perempuan 25,1%."),
    ("no_scholarship", "Tanpa beasiswa — dropout 38,7% vs penerima beasiswa 12,2%."),
    ("evening", "Kuliah malam — dropout 42,9%."),
    ("approved2_0", "0 mata kuliah lulus semester 2 — sinyal akademik yang kuat."),
    ("low_grade", "Nilai semester 1 di bawah 10 — risiko akademik meningkat."),
]


@st.cache_resource
def load_model():
    """Muat pipeline model dari folder model/ di samping app.py."""
    return joblib.load(MODEL_PATH)


def dropout_probability(model, frame: pd.DataFrame) -> np.ndarray:
    """Probabilitas kelas Dropout (kelas 1) untuk tiap baris."""
    proba = model.predict_proba(frame[MODEL_FEATURES])
    idx = list(model.classes_).index(1)
    return proba[:, idx]


def risk_level(probability: float) -> str:
    """Tingkat risiko dari probabilitas Dropout."""
    if probability >= RISK_THRESHOLD_HIGH:
        return "Tinggi"
    if probability >= RISK_THRESHOLD_MID:
        return "Sedang"
    return "Rendah"


def risk_advice(level: str) -> str:
    if level == "Tinggi":
        return (
            "Perlu bimbingan segera. Pada ambang 0,9, dari 100 siswa "
            "yang ditandai, sebagian besar memang dropout — lihat panel kinerja "
            "model untuk angka presisi pada ambang ini."
        )
    if level == "Sedang":
        return (
            "Pantau perkembangan akademik dan finansialnya secara berkala, "
            "dan tawarkan dukungan sebelum masalah membesar."
        )
    return "Tidak ada tanda bahaya kuat saat ini. Tetap pantau seperti siswa lainnya."


def triggered_signals(row: dict) -> list[str]:
    """Faktor pendorong risiko yang terpicu dari isian form."""
    triggered = []
    if row["Tuition_fees_up_to_date"] == 0:
        triggered.append(RISK_SIGNALS[0][1])
    if row["Curricular_units_1st_sem_approved"] == 0:
        triggered.append(RISK_SIGNALS[1][1])
    if row["Debtor"] == 1:
        triggered.append(RISK_SIGNALS[2][1])
    if 26 <= row["Age_at_enrollment"] <= 30:
        triggered.append(RISK_SIGNALS[3][1])
    if row["Gender"] == 1:
        triggered.append(RISK_SIGNALS[4][1])
    if row["Scholarship_holder"] == 0:
        triggered.append(RISK_SIGNALS[5][1])
    if row["Daytime_evening_attendance"] == 0:
        triggered.append(RISK_SIGNALS[6][1])
    if row["Curricular_units_2nd_sem_approved"] == 0:
        triggered.append(RISK_SIGNALS[7][1])
    if row["Curricular_units_1st_sem_grade"] < 10:
        triggered.append(RISK_SIGNALS[8][1])
    return triggered


def score_frame(model, frame: pd.DataFrame) -> pd.DataFrame:
    """Beri skor semua baris; kolom Status (bila ada) diabaikan."""
    probs = dropout_probability(model, frame)
    result = frame[MODEL_FEATURES].copy()
    result["Probabilitas Dropout"] = np.round(probs, 3)
    result["Prediksi"] = np.where(probs >= RISK_THRESHOLD_HIGH, "Dropout", "Lulus")
    result["Risiko"] = [risk_level(float(p)) for p in probs]
    return result


def select_code(label: str, mapping: dict, key: str, default_code):
    """Selectbox berlabel manusia yang mengembalikan kode aslinya."""
    codes = list(mapping.keys())
    labels = [mapping[code] for code in codes]
    index = codes.index(default_code) if default_code in codes else 0
    choice = st.selectbox(label, labels, index=index, key=key)
    return codes[labels.index(choice)]


# ------------------------------------------------------------------- halaman
st.set_page_config(
    page_title="Prediksi Dropout Siswa — Jaya Jaya Institut",
    page_icon="🎓",
    layout="wide",
)
st.title("Prediksi Dropout Siswa — Jaya Jaya Institut")
st.caption(
    "Prediksi ini adalah pendukung keputusan, bukan vonis. "
    "Keputusan akhir tentang bimbingan atau intervensi tetap di tangan manusia. "
    "Model dipakai setelah data semester 2 tersedia (akhir tahun pertama), "
    "karena fitur semester 2 baru ada pada titik waktu itu."
)

with st.expander("Kinerja model (data uji)"):
    st.markdown(
        "Metrik di bawah ini dihitung pada **data uji asli (726 siswa, "
        "proporsi asli, tanpa resampling)** — bukan dari data latih (in-sample). "
        "Ambang risiko tinggi 0,9 dipilih dari validasi silang (CV) "
        "pada data latih, bukan dari data uji, supaya angka pada ambang itu "
        "tidak terlalu optimistis."
    )
    cols = st.columns(4)
    for col, key in zip(cols, ["Akurasi", "F1 (makro)", "ROC-AUC", "PR-AUC"]):
        col.metric(key, METRICS[key])
    cols2 = st.columns(3)
    for col, key in zip(
        cols2, ["Presisi (Dropout)", "Recall (Dropout)", "F1 (Dropout)"]
    ):
        col.metric(key, METRICS[key])
    st.markdown(
        f"**Data:** total 4.424 siswa (Dropout 32,1%). "
        f"Data latih 2.904 siswa berlabel, data uji {METRICS['Jumlah data uji']} siswa. "
        f"Model terpilih: **{BEST_MODEL}** (PR-AUC CV terbaik {BEST_CV_PR_AUC})."
    )
    st.markdown(
        "**Pada ambang 0,9:** 174 siswa ditandai berisiko tinggi, "
        "recall Dropout 0,6092, presisi 0,9943. "
        "Precision@10% (10% siswa berprobabilitas tertinggi): 1,0."
    )
    st.markdown(
        "Artinya: recall menunjukkan berapa banyak siswa yang benar-benar dropout "
        "berhasil terdeteksi, sedangkan presisi menunjukkan berapa banyak siswa "
        "yang ditandai berisiko tetapi ternyata lulus (false positive — intervensi "
        "yang tidak perlu). False negative — siswa yang akhirnya dropout tetapi "
        "tidak terdeteksi — adalah kesalahan yang paling merugikan institusi, "
        "karena kesempatan bimbingan dini hilang."
    )
    st.markdown(f"**Fitur paling berpengaruh:** {TOP_FEATURES}.")

tab_single, tab_batch = st.tabs(["Prediksi 1 siswa", "Prediksi massal (CSV)"])

# ------------------------------------------------------------ prediksi satuan
with tab_single:
    st.subheader("Formulir data siswa")
    st.caption(
        "Isi semua kolom, lalu tekan Prediksi. Nilai awal sudah diisi dengan "
        "nilai yang umum — ubah sesuai data siswa."
    )
    with st.form("form_siswa"):
        st.markdown("**A. Data diri & pendaftaran**")
        a1, a2 = st.columns(2)
        with a1:
            course = select_code("Program studi", COURSE, "course", 9119)
            age = st.number_input("Usia saat pendaftaran", 17, 70, 20)
            gender = select_code("Jenis kelamin", GENDER, "gender", 1)
        with a2:
            app_mode = select_code("Jalur masuk", APPLICATION_MODE, "app_mode", 1)
            daytime = select_code("Waktu kuliah", DAYTIME, "daytime", 1)
            adm_grade = st.number_input(
                "Nilai masuk (95–190)", 95.0, 190.0, 127.0, step=0.5
            )
        st.markdown("**B. Finansial**")
        b1, b2, b3 = st.columns(3)
        with b1:
            debtor = select_code("Punya tunggakan (debtor)?", DEBTOR, "debtor", 0)
        with b2:
            tuition = select_code("Status uang kuliah", TUITION, "tuition", 1)
        with b3:
            scholar = select_code("Beasiswa", SCHOLARSHIP, "scholar", 0)
        st.markdown("**C. Akademik — semester 1**")
        c1, c2 = st.columns(2)
        with c1:
            s1_appr = st.number_input("Mata kuliah lulus semester 1", 0, 30, 5)
        with c2:
            s1_grade = st.number_input(
                "Rata-rata nilai semester 1 (0–20)", 0.0, 20.0, 12.0, step=0.5
            )
        st.markdown("**D. Akademik — semester 2**")
        d1, d2 = st.columns(2)
        with d1:
            s2_appr = st.number_input("Mata kuliah lulus semester 2", 0, 30, 5)
        with d2:
            s2_grade = st.number_input(
                "Rata-rata nilai semester 2 (0–20)", 0.0, 20.0, 12.0, step=0.5
            )
        submitted = st.form_submit_button("Prediksi", type="primary")

    if submitted:
        row = {
            "Course": course,
            "Application_mode": app_mode,
            "Daytime_evening_attendance": daytime,
            "Age_at_enrollment": age,
            "Admission_grade": adm_grade,
            "Gender": gender,
            "Scholarship_holder": scholar,
            "Debtor": debtor,
            "Tuition_fees_up_to_date": tuition,
            "Curricular_units_1st_sem_approved": s1_appr,
            "Curricular_units_1st_sem_grade": s1_grade,
            "Curricular_units_2nd_sem_approved": s2_appr,
            "Curricular_units_2nd_sem_grade": s2_grade,
        }
        model = load_model()
        prob = float(dropout_probability(model, pd.DataFrame([row]))[0])
        level = risk_level(prob)
        prediction = "Dropout" if prob >= RISK_THRESHOLD_HIGH else "Lulus"

        st.divider()
        st.subheader("Hasil prediksi")
        st.markdown(f"### Prediksi: **{prediction}**")
        st.metric("Probabilitas Dropout", f"{prob:.1%}")
        st.progress(prob)
        if level == "Tinggi":
            st.error(f"**Risiko {level}** — {risk_advice(level)}")
        elif level == "Sedang":
            st.warning(f"**Risiko {level}** — {risk_advice(level)}")
        else:
            st.success(f"**Risiko {level}** — {risk_advice(level)}")
        st.caption(
            "Tinggi bila probabilitas ≥ 0,9; "
            "Sedang bila 0,30 ≤ probabilitas < 0,9; "
            "Rendah bila probabilitas < 0,30."
        )
        signals = triggered_signals(row)
        st.markdown("**Faktor pendorong risiko pada siswa ini**")
        if signals:
            for signal in signals:
                st.markdown(f"- {signal}")
        else:
            st.markdown("- Tidak ada sinyal risiko kuat yang terdeteksi dari data yang diisi.")

# ------------------------------------------------------------- prediksi massal
with tab_batch:
    st.subheader("Skor banyak siswa sekaligus")
    st.markdown(
        "Unggah file CSV dengan pemisah kolom **titik koma (`;`)** dan "
        "ke-13 kolom MODEL_FEATURES. Kolom `Status` boleh ada atau tidak — "
        "bila ada, kolom itu diabaikan dan semua baris tetap diberi skor, "
        "termasuk baris tanpa label."
    )
    st.code(";".join(MODEL_FEATURES), language="text")
    uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
    if uploaded is not None:
        try:
            df_in = pd.read_csv(uploaded, sep=";")
        except Exception as exc:  # noqa: BLE001 - tampilkan pesan baca CSV apa adanya
            st.error(f"Gagal membaca CSV: {exc}")
            st.stop()
        missing = [col for col in MODEL_FEATURES if col not in df_in.columns]
        if missing:
            st.error("Kolom berikut tidak ditemukan di file: " + ", ".join(missing))
            st.stop()
        model = load_model()
        with st.spinner("Menghitung prediksi..."):
            scored = score_frame(model, df_in)
        st.success(f"Selesai — {len(scored)} baris diprediksi.")
        k1, k2, k3 = st.columns(3)
        k1.metric("Risiko Tinggi", int((scored["Risiko"] == "Tinggi").sum()))
        k2.metric("Risiko Sedang", int((scored["Risiko"] == "Sedang").sum()))
        k3.metric("Risiko Rendah", int((scored["Risiko"] == "Rendah").sum()))
        show_cols = ["Prediksi", "Probabilitas Dropout", "Risiko"] + MODEL_FEATURES
        st.dataframe(scored[show_cols], use_container_width=True)
        st.download_button(
            "Unduh hasil (CSV)",
            scored.to_csv(index=False, sep=";").encode("utf-8"),
            file_name="hasil_prediksi_dropout.csv",
            mime="text/csv",
        )

st.divider()
st.caption(
    "Jaya Jaya Institut — Submission Akhir Dicoding 590. "
    "Dataset: Students' Dropout and Academic Success (4.424 siswa). "
    "Model tidak menggantikan penilaian manusia."
)
