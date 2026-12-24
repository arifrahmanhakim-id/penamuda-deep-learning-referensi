"""Perilaku autograd yang sering mengejutkan, yaitu penumpukan gradien, pemutusan graf, dan titik patah ReLU."""
import torch

w = torch.tensor(3.0, requires_grad=True)
for i in range(3):
    (w ** 2).backward()
    print(f"panggilan {i + 1}: gradien tersimpan {w.grad.item():.0f}")
w.grad = None
(w ** 2).backward()
print(f"sesudah dikosongkan: {w.grad.item():.0f}")

u = w ** 2
print("terhubung ke graf  :", u.requires_grad, "| sesudah detach:", u.detach().requires_grad)
with torch.no_grad():
    print("di dalam no_grad   :", (w ** 2).requires_grad)

a = torch.tensor([-1.0, 0.0, 2.0], requires_grad=True)
torch.relu(a).sum().backward()
print("turunan ReLU di -1, 0, 2:", a.grad.tolist())
