"""Gradien jaringan mangga 2-2-1 yang dihitung sendiri, dibandingkan dengan autograd, lalu satu langkah perbaikan."""
import torch

x, y = torch.tensor([0.9, 1.0]), 0.0                     # mangga C, tidak layak
W1 = torch.tensor([[4.0, 2.0], [-3.0, 5.0]], requires_grad=True)
b1 = torch.tensor([-3.0, -1.0], requires_grad=True)
w2 = torch.tensor([2.0, -4.0], requires_grad=True)
b2 = torch.tensor(-1.0, requires_grad=True)
P = [W1, b1, w2, b2]
angka = lambda t: [round(v, 4) for v in t.flatten().tolist()]


def maju():
    z1 = W1 @ x + b1
    h = torch.relu(z1)
    z2 = w2 @ h + b2
    p = torch.sigmoid(z2)
    return z1, h, p, -(y * torch.log(p) + (1 - y) * torch.log(1 - p))


z1, h, p, rugi = maju()
with torch.no_grad():                                    # mundur, dihitung sendiri
    d2 = p - y                                           # isyarat di keluaran
    g_w2, g_b2 = d2 * h, d2
    d1 = d2 * w2 * (z1 > 0)                              # isyarat di lapisan tersembunyi
    g_W1, g_b1 = torch.outer(d1, x), d1
rugi.backward()                                          # mundur oleh autograd
print(f"peluang {p.item():.4f}   rugi {rugi.item():.4f}")
for nama, g, q in zip(("W1", "b1", "w2", "b2"), (g_W1, g_b1, g_w2, g_b2), P):
    print(f"{nama}  sendiri {angka(g)}  selisih {(g - q.grad).abs().max():.0e}")
with torch.no_grad():
    for q in P:
        q -= 0.1 * q.grad
print(f"sesudah satu langkah: peluang {maju()[2].item():.4f}   rugi {maju()[3].item():.4f}")
