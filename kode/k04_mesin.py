"""Mesin diferensiasi otomatis kecil untuk bilangan tunggal, diuji terhadap PyTorch."""
import math, torch


class Nilai:
    def __init__(self, data, asal=()):
        # asal berisi pasangan (simpul, turunan setempat)
        self.data, self.asal, self.grad = data, asal, 0.0

    def __add__(self, o):
        o = o if isinstance(o, Nilai) else Nilai(o)
        return Nilai(self.data + o.data, [(self, 1.0), (o, 1.0)])

    def __mul__(self, o):
        o = o if isinstance(o, Nilai) else Nilai(o)
        asal = [(self, o.data), (o, self.data)]
        return Nilai(self.data * o.data, asal)

    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data))
        return Nilai(s, [(self, s * (1 - s))])

    def mundur(self):
        urutan, sudah = [], set()

        def kunjungi(n):
            if id(n) not in sudah:
                sudah.add(id(n))
                for m, _ in n.asal:
                    kunjungi(m)
                urutan.append(n)

        kunjungi(self)
        self.grad = 1.0
        for n in reversed(urutan):
            for m, turunan in n.asal:
                m.grad += n.grad * turunan


def fungsi(w, b):                    # w dipakai dua kali
    u = w * 2.0 + b
    return (u * w).sigmoid() if isinstance(u, Nilai) else torch.sigmoid(u * w)


w, b = Nilai(0.5), Nilai(1.0)
f = fungsi(w, b)
f.mundur()
print(f"mesin kecil  f = {f.data:.6f}   df/dw = {w.grad:.6f}   df/db = {b.grad:.6f}")
w, b = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (0.5, 1.0))
f = fungsi(w, b)
f.backward()
print(f"PyTorch      f = {f.item():.6f}   df/dw = {w.grad.item():.6f}   df/db = {b.grad.item():.6f}")
