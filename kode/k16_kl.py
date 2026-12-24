"""Divergensi KL antara sebaran kode dan sebaran baku, rumus dibandingkan dengan pengambilan contoh."""
import torch

g = torch.Generator().manual_seed(0)
kl = lambda m, s: 0.5 * (m ** 2 + s ** 2 - 1) - torch.log(s)
for m, s in ((0.0, 1.0), (1.0, 1.0), (1.0, 0.5), (0.0, 0.1)):
    m, s = torch.tensor(m), torch.tensor(s)
    z = m + s * torch.randn(1_000_000, generator=g)      # cara reparameterisasi
    log = lambda z, m, s: -0.5 * ((z - m) / s) ** 2 - torch.log(s)
    contoh = (log(z, m, s) - log(z, torch.tensor(0.0), torch.tensor(1.0))).mean()
    print(f"rata-rata {m:.1f}  simpangan {s:.1f}   rumus {kl(m, s):.4f}   dari contoh {contoh:.4f}")
