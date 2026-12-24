"""Mengecilkan jaringan dengan kuantisasi, pemangkasan, dan penyulingan."""
import copy, io, torch
from torch import nn
from k09_data import muat

torch.set_num_threads(1)
X, y, U, u = muat(12000, 3000)


def buat(n):
    return nn.Sequential(nn.Flatten(), nn.Linear(784, n), nn.ReLU(), nn.Linear(n, n), nn.ReLU(), nn.Linear(n, 10))


def latih(net, rugi, langkah=900):
    opt = torch.optim.Adam(net.parameters(), 0.001)
    for _ in range(langkah):
        b = torch.randint(0, len(X), (64,))
        opt.zero_grad()
        rugi(net(X[b]), b).backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def nilai(net):
    f = io.BytesIO()
    torch.save(net.state_dict(), f)
    return (net(U).argmax(1) == u).float().mean().item(), f.tell() / 1024


if __name__ == "__main__":
    w = torch.tensor([-0.62, 0.10, 0.35, 1.27])
    s = w.abs().max() / 127
    q = (w / s).round()
    print(f"skala {s:.4f}   bilangan bulat {q.int().tolist()}   kembali {[round(v, 3) for v in (q * s).tolist()]}")
    biasa = lambda z, b: nn.functional.cross_entropy(z, y[b])
    torch.manual_seed(0)
    besar = latih(buat(512), biasa)
    a, k = nilai(besar)
    print(f"model besar                akurasi {a:.3f}   berkas {k:7.0f} KB")
    torch.backends.quantized.engine = "fbgemm"
    a, k = nilai(torch.ao.quantization.quantize_dynamic(besar, {nn.Linear}, dtype=torch.qint8))
    print(f"kuantisasi 8 bit           akurasi {a:.3f}   berkas {k:7.0f} KB")
    for bagian in (0.5, 0.8, 0.9, 0.95):
        net = copy.deepcopy(besar)
        L = [net[1], net[3]]
        for m in L:
            batas = m.weight.abs().flatten().kthvalue(int(bagian * m.weight.numel())).values
            m.topeng = m.weight.abs() > batas
            m.weight.data *= m.topeng
            m.weight.register_hook(lambda g, m=m: g * m.topeng)      # bobot nol tetap nol
        awal = nilai(net)[0]
        latih(net, biasa, 200)
        print(f"dipangkas {bagian:4.2f}             akurasi {awal:.3f}   setelah dilatih lagi {nilai(net)[0]:.3f}")
    with torch.no_grad():
        guru = besar(X)

    def suling(z, b, T=3.0):
        lunak = nn.functional.kl_div((z / T).log_softmax(1), (guru[b] / T).softmax(1), reduction="batchmean")
        return 0.3 * biasa(z, b) + 0.7 * T * T * lunak

    for nama, r in (("model kecil dari awal", biasa), ("model kecil hasil suling", suling)):
        h = []
        for g in range(3):
            torch.manual_seed(g)
            a, k = nilai(latih(buat(16), r))
            h.append(a)
        h = torch.tensor(h)
        print(f"{nama:<26} akurasi {h.mean():.3f} ± {h.std():.3f}   berkas {k:.0f} KB")
