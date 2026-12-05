import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Risiko Gagal Bayar Pinjaman",
    page_icon="💳",
    layout="centered",
)

# Memuat pipeline model terbaik yang sudah disimpan
model = joblib.load("model_terbaik.pkl")

st.title("Prediksi Risiko Gagal Bayar Pinjaman")
st.write(
    "Masukkan data profil calon peminjam di bawah ini untuk memprediksi tingkat"
    " risiko gagal bayar menggunakan model Machine Learning."
)

pendapatan = st.number_input(
    "Pendapatan Bulanan (Rp)",
    min_value=0,
    max_value=100_000_000,
    value=5_000_000,
    step=500_000,
)
usia = st.number_input("Usia (tahun)", min_value=18, max_value=100, value=30)
lama_kerja = st.number_input(
    "Lama Bekerja (tahun)", min_value=0, max_value=60, value=3
)

if st.button("Prediksi", type="primary"):
  data_baru = pd.DataFrame(
      [[pendapatan, usia, lama_kerja]],
      columns=["pendapatan", "usia", "lama_kerja"],
  )
  prediksi = model.predict(data_baru)[0]
  probabilitas = model.predict_proba(data_baru)[0][1]

  if prediksi == 1:
    st.error(
        f"⚠️ RISIKO TINGGI gagal bayar (probabilitas: {probabilitas:.1%})"
    )
    st.info(
        "Rekomendasi: Lakukan verifikasi agunan tambahan atau tinjau ulang"
        " plafon pinjaman."
    )
  else:
    st.success(
        f"✅ RISIKO RENDAH gagal bayar (probabilitas: {probabilitas:.1%})"
    )
    st.info("Rekomendasi: Pengajuan pinjaman dapat diproses ke tahap berikutnya.")
