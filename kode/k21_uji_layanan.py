"""Menguji layanan pemeriksa mutu dengan foto sungguhan, berkas rusak, dan antrean petugas."""
import io, time, numpy as np
from PIL import Image
from k09_data import muat
from k21_data import foto
from k21_layanan import buat_layanan

_, _, U, u = muat(10, 3000)
T, t = foto(U, u, 2)


def png(x):
    b = io.BytesIO()
    Image.fromarray(((1 - x[0].numpy()) * 255).round().astype(np.uint8)).save(b, "PNG")
    b.seek(0)
    return b


k = buat_layanan(":memory:").test_client()
kirim = lambda b: k.post("/periksa", data={"foto": (b, "foto.png")})
for i in range(3):
    r = kirim(png(T[i])).get_json()
    print(f"foto {i}   sebenarnya {['baik', 'cacat'][t[i]]:<6} tindakan {r['tindakan']:<16} yakin {r['yakin']}")
print("tanpa foto    ", (r := k.post("/periksa")).status_code, r.get_json())
print("bukan gambar  ", (r := kirim(io.BytesIO(b"bukan gambar"))).status_code, r.get_json())
mulai, tindakan = time.perf_counter(), []
for x in T[3:203]:
    tindakan.append(kirim(png(x)).get_json()["tindakan"])
detik = time.perf_counter() - mulai
antre = k.get("/antrean").get_json()
print("200 foto berikutnya", {a: tindakan.count(a) for a in ("baik", "cacat", "periksa petugas")})
print("antrean berisi", len(antre), "foto, keyakinan terendah", antre[0]["yakin"])
r = k.post(f"/antrean/{antre[0]['id']}", json={"putusan": "baik"})
print("putusan petugas", r.get_json(), " sisa antrean", len(k.get("/antrean").get_json()))
print("rata-rata di bawah 50 milidetik per foto:", detik / 200 < 0.05)
