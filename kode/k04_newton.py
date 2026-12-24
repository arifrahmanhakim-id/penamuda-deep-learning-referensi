"""Turunan kedua dan langkah Newton dibandingkan dengan penurunan gradien biasa."""
import torch

f = lambda w: (w[0] - 1) ** 2 + 10 * (w[1] + 0.5) ** 2 + 0.5 * w[0] ** 4
w = torch.tensor([2.0, 1.0])
H = torch.autograd.functional.hessian(f, w)
print("matriks turunan kedua di titik awal", [[round(v, 2) for v in b] for b in H.tolist()])
x = w.clone().requires_grad_()
g, = torch.autograd.grad(f(x), x, create_graph=True)
v = torch.tensor([1.0, 2.0])
print("dikalikan vektor (1; 2)", torch.autograd.grad(g @ v, x)[0].tolist(), " langsung", (H @ v).tolist())
print("langkah " + "".join(f"{i:9d}" for i in (1, 2, 4, 6, 20, 100)))
for nama in ("gradien", "Newton"):
    x = w.clone()
    baris = []
    for i in range(1, 101):
        g = torch.autograd.functional.jacobian(f, x)
        x = x - (0.03 * g if nama == "gradien" else torch.linalg.solve(torch.autograd.functional.hessian(f, x), g))
        if i in (1, 2, 4, 6, 20, 100):
            baris.append(f"{f(x).item():9.5f}")
    print(f"{nama:<8}" + "".join(baris))
