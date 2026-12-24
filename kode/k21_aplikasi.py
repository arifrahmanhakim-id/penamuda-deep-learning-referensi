"""Halaman Streamlit untuk memeriksa mutu satu foto dan mencatat putusan petugas."""
import csv, time
import streamlit as st
from PIL import Image
from k21_layanan import ket, periksa

st.set_page_config(page_title="Pemeriksa Mutu")
st.title("Pemeriksa Mutu Pakaian")
st.caption(f"Model versi {ket['versi']}, akurasi uji {ket['akurasi_uji']}")
berkas = st.file_uploader("Pilih foto berlatar putih", type=["png", "jpg"])
if berkas:
    tindakan, tebakan, yakin = periksa(berkas)
    kiri, kanan = st.columns(2)
    kiri.image(Image.open(berkas), width=220)
    kanan.metric("Hasil", tindakan)
    kanan.write(f"Tebakan model adalah {tebakan} dengan keyakinan {yakin:.2f}.")
    if tindakan == "periksa petugas":
        putusan = kanan.radio("Putusan petugas", ["baik", "cacat"], index=None, horizontal=True)
        if kanan.button("Simpan", disabled=putusan is None):
            with open("../data/putusan.csv", "a", newline="") as f:
                csv.writer(f).writerow([int(time.time()), berkas.name, tebakan, round(yakin, 3), putusan])
            kanan.success(f"Putusan {putusan} tersimpan.")
