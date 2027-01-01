import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Klasifikasi Varietas Beras", page_icon="🌾")


@st.cache_resource
def muat_model():
    return joblib.load(Path(__file__).parent / "model.joblib")


paket = muat_model()

st.title("🌾 Klasifikasi Varietas Beras")
st.write("Prediksi varietas **Cammeo** atau **Osmancik** dari ukuran bentuk butir beras.")
st.caption(f"Model: {paket['nama_model']} | Akurasi data uji: {paket['akurasi']:.2%}")
st.caption("Akurasi diukur pada 20% data yang tidak dipakai melatih model, "
           "bukan jaminan untuk setiap prediksi.")

KETERANGAN = {
    "Area": "Luas butir (jumlah piksel)",
    "Perimeter": "Keliling butir (piksel)",
    "Major_Axis_Length": "Panjang sumbu utama (piksel)",
    "Minor_Axis_Length": "Panjang sumbu minor (piksel)",
    "Eccentricity": "Tingkat kelonjongan (0-1)",
    "Extent": "Rasio luas butir terhadap kotak pembatasnya (0-1)",
}

with st.form("input"):
    kolom = st.columns(2)
    nilai = {}
    for i, f in enumerate(paket["fitur"]):
        r = paket["rentang"][f]
        nilai[f] = kolom[i % 2].number_input(
            f, min_value=r["min"], max_value=r["max"], value=r["median"],
            format="%.4f", help=f"{KETERANGAN[f]}. Rentang data: {r['min']:.4f} s.d. {r['max']:.4f}")
    kirim = st.form_submit_button("Prediksi")

if kirim:
    data = pd.DataFrame([nilai])[paket["fitur"]]
    model = paket["model"]
    hasil = model.predict(data)[0]
    peluang = model.predict_proba(data)[0]
    st.success(f"Varietas beras: **{hasil}**")
    st.dataframe(pd.DataFrame({"Varietas": model.classes_,
                               "Probabilitas": [f"{p:.2%}" for p in peluang]}),
                 hide_index=True)
    st.caption("Probabilitas adalah perkiraan model, bukan tingkat kepastian.")
