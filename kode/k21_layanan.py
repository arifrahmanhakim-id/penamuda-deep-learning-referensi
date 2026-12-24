"""Layanan Flask yang menerima foto, menjawab mutunya, dan menyimpan foto yang meragukan ke antrean."""
import io, json, sqlite3, time
import numpy as np, torch
from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError
from k21_latih import buat

ket = json.load(open("../data/mutu.json"))
net = buat().eval()
net.load_state_dict(torch.load("../data/mutu.pt", weights_only=True))


def periksa(berkas):
    """Mengembalikan hasil dan keyakinan untuk satu foto berlatar putih."""
    g = Image.open(berkas).convert("L").resize((28, 28))
    x = 1 - torch.tensor(np.array(g, dtype=np.float32) / 255)[None, None]
    with torch.no_grad():
        p = (net(x) / ket["suhu"]).softmax(1)[0]
    yakin = p.max().item()
    hasil = ["baik", "cacat"][p.argmax()]
    return (hasil if yakin >= ket["batas"] else "periksa petugas"), hasil, yakin


def buat_layanan(basis="../data/antrean.db"):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024    # foto paling besar 2 MB
    db = sqlite3.connect(basis, check_same_thread=False)
    db.execute("create table if not exists antrean (id integer primary key, tebakan text, yakin real, waktu real, putusan text)")

    @app.post("/periksa")
    def terima():
        foto = request.files.get("foto")
        if foto is None:
            return jsonify(galat="kolom foto kosong"), 400
        try:
            tindakan, tebakan, yakin = periksa(io.BytesIO(foto.read()))
        except (UnidentifiedImageError, OSError):
            return jsonify(galat="berkas bukan gambar"), 400
        if tindakan == "periksa petugas":
            with db:
                db.execute("insert into antrean (tebakan, yakin, waktu) values (?, ?, ?)", (tebakan, yakin, time.time()))
        return jsonify(tindakan=tindakan, tebakan=tebakan, yakin=round(yakin, 3), versi=ket["versi"])

    @app.get("/antrean")
    def lihat():
        baris = db.execute("select id, tebakan, yakin from antrean where putusan is null order by yakin").fetchall()
        return jsonify([dict(id=a, tebakan=b, yakin=round(c, 3)) for a, b, c in baris])

    @app.post("/antrean/<int:nomor>")
    def putuskan(nomor):
        putusan = (request.get_json(silent=True) or {}).get("putusan")
        if putusan not in ("baik", "cacat"):
            return jsonify(galat="putusan harus baik atau cacat"), 400
        with db:
            n = db.execute("update antrean set putusan = ? where id = ?", (putusan, nomor)).rowcount
        return (jsonify(pesan="tersimpan"), 200) if n else (jsonify(galat="nomor tidak ada"), 404)

    return app


if __name__ == "__main__":
    buat_layanan().run(port=5000)
