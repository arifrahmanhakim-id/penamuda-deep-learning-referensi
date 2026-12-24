"""Menemukan dokumen yang relevan sebelum menyusun jawaban, langkah pertama pada RAG."""
from sklearn.feature_extraction.text import TfidfVectorizer

dok = ["Pengembalian barang diterima paling lambat tujuh hari sejak barang sampai.",
       "Biaya kirim ditanggung toko untuk belanja di atas dua ratus ribu rupiah.",
       "Barang elektronik bergaransi satu tahun, kecuali rusak karena air.",
       "Toko tutup pada hari Minggu dan hari libur nasional."]
v = TfidfVectorizer().fit(dok)
for tanya in ("berapa hari batas pengembalian barang", "apakah garansi berlaku bila rusak karena air", "berapa gaji pegawai toko", "siapa nama direktur"):
    s = (v.transform([tanya]) @ v.transform(dok).T).toarray()[0]
    i = s.argmax()
    print(f"{tanya}\n  skor {s[i]:.3f}  " + (f"dokumen {i + 1}" if s[i] > 0.25 else "di bawah batas 0,25, jawab tidak tahu"))
