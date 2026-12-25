# Deep Learning

Kode, notebook, dan data untuk buku referensi **Deep Learning, Dari Jaringan Saraf Tiruan hingga Transformer dan Model Generatif** karya Arif Rahman Hakim dan Nur Ichsan Utama (Penamuda Media, Januari 2027).

Semua keluaran program yang tercetak di dalam buku berasal dari kode di repositori ini. Seluruh percobaan berjalan di CPU, tanpa GPU.

## Isi repositori

| Folder | Isi |
|---|---|
| `notebook/` | Satu notebook untuk setiap bab, dapat dibuka di Jupyter atau Google Colab |
| `kode/` | Program Python `k01_*.py` sampai `k21_*.py`, bernomor menurut bab. Berkas `hasil_*.txt` memuat keluarannya |
| `data/` | Potongan Fashion-MNIST, model pemeriksa mutu, dan foto contoh |

## Mulai cepat

Python 3.12 dianjurkan karena versi itulah yang dipakai untuk menghasilkan keluaran di buku.

```bash
git clone https://github.com/arifrahmanhakim-id/penamuda-deep-learning-referensi.git
cd penamuda-deep-learning-referensi
python -m venv dl-env
source dl-env/bin/activate        # Windows: dl-env\Scripts\activate
pip install -r requirements.txt
cd kode
python k03_neuron.py
```

Program dijalankan dari folder `kode/`. Enam program menyimpan gambarnya di `buku/gambar/`. Tanpa memasang apa pun, notebook dapat dibuka langsung di Google Colab melalui tautan pada tabel di bawah. Angka terakhir di belakang koma dapat sedikit berbeda pada komputer atau versi pustaka yang lain.

## Aplikasi pemeriksa mutu

Bab 21 menyediakan layanan Flask dan halaman Streamlit yang memakai inti model yang sama. Keduanya dijalankan dari folder `kode/`.

```bash
python k21_latih.py                 # melatih model, hanya sekali
streamlit run k21_aplikasi.py       # halaman untuk petugas
python k21_uji_layanan.py           # menguji layanan Flask
```

## Bab dan berkasnya

| Bab | Judul | Notebook | Program |
|---|---|---|---|
| 1 | Pembelajaran Representasi | [Jupyter](notebook/bab01_pembelajaran_representasi.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab01_pembelajaran_representasi.ipynb) | [`k01_perbandingan.py`](kode/k01_perbandingan.py), [`k01_representasi.py`](kode/k01_representasi.py), [`k01_ukuran_data.py`](kode/k01_ukuran_data.py) |
| 2 | Landasan Matematika | [Jupyter](notebook/bab02_landasan_matematika.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab02_landasan_matematika.ipynb) | [`k02_dimensi.py`](kode/k02_dimensi.py), [`k02_kestabilan.py`](kode/k02_kestabilan.py), [`k02_peluang.py`](kode/k02_peluang.py), [`k02_svd.py`](kode/k02_svd.py), [`k02_tensor.py`](kode/k02_tensor.py), [`k02_turunan.py`](kode/k02_turunan.py) |
| 3 | Jaringan Saraf Tiruan | [Jupyter](notebook/bab03_jaringan_saraf_tiruan.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab03_jaringan_saraf_tiruan.ipynb) | [`k03_aproksimasi.py`](kode/k03_aproksimasi.py), [`k03_neuron.py`](kode/k03_neuron.py), [`k03_pelatihan.py`](kode/k03_pelatihan.py), [`k03_perceptron.py`](kode/k03_perceptron.py), [`k03_spiral.py`](kode/k03_spiral.py) |
| 4 | Propagasi Balik dan Diferensiasi Otomatis | [Jupyter](notebook/bab04_propagasi_balik_dan_diferensiasi_otomati.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab04_propagasi_balik_dan_diferensiasi_otomati.ipynb) | [`k04_autograd.py`](kode/k04_autograd.py), [`k04_biaya.py`](kode/k04_biaya.py), [`k04_mesin.py`](kode/k04_mesin.py), [`k04_mundur.py`](kode/k04_mundur.py), [`k04_newton.py`](kode/k04_newton.py) |
| 5 | Fungsi Rugi dan Optimisasi | [Jupyter](notebook/bab05_fungsi_rugi_dan_optimisasi.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab05_fungsi_rugi_dan_optimisasi.ipynb) | [`k05_cari.py`](kode/k05_cari.py), [`k05_jadwal.py`](kode/k05_jadwal.py), [`k05_langkah.py`](kode/k05_langkah.py), [`k05_pengoptimal.py`](kode/k05_pengoptimal.py), [`k05_rugi.py`](kode/k05_rugi.py) |
| 6 | Kestabilan Jaringan Dalam | [Jupyter](notebook/bab06_kestabilan_jaringan_dalam.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab06_kestabilan_jaringan_dalam.ipynb) | [`k06_gradien.py`](kode/k06_gradien.py), [`k06_kedalaman.py`](kode/k06_kedalaman.py), [`k06_mati.py`](kode/k06_mati.py), [`k06_norma.py`](kode/k06_norma.py), [`k06_sinyal.py`](kode/k06_sinyal.py) |
| 7 | Generalisasi dan Regularisasi | [Jupyter](notebook/bab07_generalisasi_dan_regularisasi.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab07_generalisasi_dan_regularisasi.ipynb) | [`k07_ansambel.py`](kode/k07_ansambel.py), [`k07_ganda.py`](kode/k07_ganda.py), [`k07_kurva.py`](kode/k07_kurva.py), [`k07_polinomial.py`](kode/k07_polinomial.py), [`k07_regularisasi.py`](kode/k07_regularisasi.py) |
| 8 | Evaluasi dan Rancangan Percobaan | [Jupyter](notebook/bab08_evaluasi_dan_rancangan_percobaan.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab08_evaluasi_dan_rancangan_percobaan.ipynb) | [`k08_banding.py`](kode/k08_banding.py), [`k08_bocor.py`](kode/k08_bocor.py), [`k08_golongan.py`](kode/k08_golongan.py), [`k08_kalibrasi.py`](kode/k08_kalibrasi.py), [`k08_langka.py`](kode/k08_langka.py), [`k08_lipatan.py`](kode/k08_lipatan.py), [`k08_mcnemar.py`](kode/k08_mcnemar.py), [`k08_ukuran.py`](kode/k08_ukuran.py) |
| 9 | Jaringan Konvolusi | [Jupyter](notebook/bab09_jaringan_konvolusi.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab09_jaringan_konvolusi.ipynb) | [`k09_bidang.py`](kode/k09_bidang.py), [`k09_dasar.py`](kode/k09_dasar.py), [`k09_data.py`](kode/k09_data.py), [`k09_fashion.py`](kode/k09_fashion.py), [`k09_gambar.py`](kode/k09_gambar.py), [`k09_geser.py`](kode/k09_geser.py), [`k09_sinyal.py`](kode/k09_sinyal.py) |
| 10 | Pengenalan Visual Modern | [Jupyter](notebook/bab10_pengenalan_visual_modern.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab10_pengenalan_visual_modern.ipynb) | [`k10_banding.py`](kode/k10_banding.py), [`k10_blok.py`](kode/k10_blok.py), [`k10_deteksi.py`](kode/k10_deteksi.py), [`k10_segmentasi.py`](kode/k10_segmentasi.py), [`k10_ubahan.py`](kode/k10_ubahan.py) |
| 11 | Jaringan Sekuensial | [Jupyter](notebook/bab11_jaringan_sekuensial.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab11_jaringan_sekuensial.ipynb) | [`k11_bisa.py`](kode/k11_bisa.py), [`k11_data.py`](kode/k11_data.py), [`k11_deret.py`](kode/k11_deret.py), [`k11_gradien.py`](kode/k11_gradien.py), [`k11_ingat.py`](kode/k11_ingat.py), [`k11_rnn.py`](kode/k11_rnn.py), [`k11_sentimen.py`](kode/k11_sentimen.py) |
| 12 | Attention dan Transformer | [Jupyter](notebook/bab12_attention_dan_transformer.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab12_attention_dan_transformer.ipynb) | [`k12_gpt.py`](kode/k12_gpt.py), [`k12_perhatian.py`](kode/k12_perhatian.py), [`k12_pilih.py`](kode/k12_pilih.py), [`k12_simpan.py`](kode/k12_simpan.py), [`k12_temu.py`](kode/k12_temu.py), [`k12_urutan.py`](kode/k12_urutan.py) |
| 13 | Jaringan Saraf Graf | [Jupyter](notebook/bab13_jaringan_saraf_graf.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab13_jaringan_saraf_graf.ipynb) | [`k13_dalam.py`](kode/k13_dalam.py), [`k13_graf.py`](kode/k13_graf.py), [`k13_karate.py`](kode/k13_karate.py), [`k13_pesan.py`](kode/k13_pesan.py), [`k13_simpul.py`](kode/k13_simpul.py), [`k13_sisi.py`](kode/k13_sisi.py) |
| 14 | Data Tabular dan Rekomendasi | [Jupyter](notebook/bab14_data_tabular_dan_rekomendasi.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab14_data_tabular_dan_rekomendasi.ipynb) | [`k14_data.py`](kode/k14_data.py), [`k14_kosong.py`](kode/k14_kosong.py), [`k14_mirip.py`](kode/k14_mirip.py), [`k14_rekomendasi.py`](kode/k14_rekomendasi.py), [`k14_tabel.py`](kode/k14_tabel.py) |
| 15 | Transfer dan Pembelajaran Swasupervisi | [Jupyter](notebook/bab15_transfer_dan_pembelajaran_swasupervisi.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab15_transfer_dan_pembelajaran_swasupervisi.ipynb) | [`k15_kontras.py`](kode/k15_kontras.py), [`k15_lora.py`](kode/k15_lora.py), [`k15_semu.py`](kode/k15_semu.py), [`k15_transfer.py`](kode/k15_transfer.py) |
| 16 | Autoencoder dan Model Laten | [Jupyter](notebook/bab16_autoencoder_dan_model_laten.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab16_autoencoder_dan_model_laten.ipynb) | [`k16_ae.py`](kode/k16_ae.py), [`k16_anomali.py`](kode/k16_anomali.py), [`k16_cari.py`](kode/k16_cari.py), [`k16_derau.py`](kode/k16_derau.py), [`k16_kl.py`](kode/k16_kl.py), [`k16_vae.py`](kode/k16_vae.py) |
| 17 | GAN dan Model Difusi | [Jupyter](notebook/bab17_gan_dan_model_difusi.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab17_gan_dan_model_difusi.ipynb) | [`k17_citra.py`](kode/k17_citra.py), [`k17_data.py`](kode/k17_data.py), [`k17_difusi.py`](kode/k17_difusi.py), [`k17_fid.py`](kode/k17_fid.py), [`k17_gan.py`](kode/k17_gan.py), [`k17_jadwal.py`](kode/k17_jadwal.py) |
| 18 | Reinforcement Learning | [Jupyter](notebook/bab18_reinforcement_learning.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab18_reinforcement_learning.ipynb) | [`k18_bandit.py`](kode/k18_bandit.py), [`k18_kebijakan.py`](kode/k18_kebijakan.py), [`k18_konteks.py`](kode/k18_konteks.py), [`k18_labirin.py`](kode/k18_labirin.py), [`k18_nilai.py`](kode/k18_nilai.py), [`k18_stok.py`](kode/k18_stok.py), [`k18_tongkat.py`](kode/k18_tongkat.py) |
| 19 | Perancangan Proyek | [Jupyter](notebook/bab19_perancangan_proyek.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab19_perancangan_proyek.ipynb) | [`k19_kurva.py`](kode/k19_kurva.py), [`k19_peka.py`](kode/k19_peka.py), [`k19_pelanggan.py`](kode/k19_pelanggan.py), [`k19_uji.py`](kode/k19_uji.py) |
| 20 | Keandalan, Penjelasan, dan Keadilan | [Jupyter](notebook/bab20_keandalan_penjelasan_dan_keadilan.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab20_keandalan_penjelasan_dan_keadilan.ipynb) | [`k20_adil.py`](kode/k20_adil.py), [`k20_geser.py`](kode/k20_geser.py), [`k20_gradcam.py`](kode/k20_gradcam.py), [`k20_konformal.py`](kode/k20_konformal.py), [`k20_lime.py`](kode/k20_lime.py), [`k20_serang.py`](kode/k20_serang.py), [`k20_shapley.py`](kode/k20_shapley.py) |
| 21 | Efisiensi dan Penyebaran | [Jupyter](notebook/bab21_efisiensi_dan_penyebaran.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-deep-learning-referensi/blob/main/notebook/bab21_efisiensi_dan_penyebaran.ipynb) | [`k21_aktif.py`](kode/k21_aktif.py), [`k21_antrean.py`](kode/k21_antrean.py), [`k21_aplikasi.py`](kode/k21_aplikasi.py), [`k21_data.py`](kode/k21_data.py), [`k21_kecil.py`](kode/k21_kecil.py), [`k21_latih.py`](kode/k21_latih.py), [`k21_layanan.py`](kode/k21_layanan.py), [`k21_pantau.py`](kode/k21_pantau.py), [`k21_uji_layanan.py`](kode/k21_uji_layanan.py) |

Lampiran padanan Keras memakai [`lampiran_keras.py`](kode/lampiran_keras.py), yang memerlukan `pip install tensorflow==2.16.2 keras==3.16.0`.

## Lisensi data

Fashion-MNIST berasal dari Zalando Research dengan lisensi MIT. Data klub karate dan data angka tulisan tangan berasal dari pustaka NetworkX dan scikit-learn. Data lain dibuat oleh program di repositori ini.
