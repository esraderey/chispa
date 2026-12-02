"""Optimizador híbrido de Arges: Muon sobre las matrices 2D de los bloques (140 en el modelo exportable, más las del
cabezal MTP) y AdamW sobre embed_tokens y los vectores 1D de RMSNorm.

Muon: momento de Nesterov 0.95, 5 iteraciones de Newton-Schulz en bf16, escala max(1, filas/columnas)^0.5 y decaimiento
de pesos cauto: solo decae las coordenadas en las que la actualización y el parámetro tienen el mismo signo.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def newton_schulz5(G, pasos=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    alta = G.size(-2) > G.size(-1)
    if alta:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(pasos):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if alta else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.015, momentum=0.95, nesterov=True, ns_pasos=5, wd=0.01):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_pasos=ns_pasos, wd=wd))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p.grad)
                buf = st["buf"]; buf.lerp_(p.grad, 1 - g["momentum"])
                u = p.grad.lerp(buf, g["momentum"]) if g["nesterov"] else buf
                u = newton_schulz5(u, g["ns_pasos"]).to(p.dtype)
                u.mul_(max(1.0, p.size(-2) / p.size(-1)) ** 0.5)
                if g["wd"]:
                    p.sub_(p * ((u * p) > 0), alpha=g["lr"] * g["wd"])  # decaimiento cauto
                p.add_(u, alpha=-g["lr"])


def optimizadores(model, lr_muon=0.015, lr_adam=3e-4, wd_muon=0.01, wd_adam=0.05):
    """Devuelve [Muon, AdamW]. Cada grupo guarda su lr base en "lr0" para el calendario.

    El wd de AdamW se aplica a embed_tokens y no a las ganancias de RMSNorm (decaerlas hacia 0 apaga la normalización).
    """
    muon, emb, vec = [], [], []
    for n, p in model.named_parameters():
        (emb if "embed_tokens" in n else muon if p.ndim == 2 else vec).append(p)
    fused = next(model.parameters()).is_cuda
    opts = [Muon(muon, lr=lr_muon, wd=wd_muon),
            torch.optim.AdamW([{"params": emb, "weight_decay": wd_adam}, {"params": vec, "weight_decay": 0.0}],
                              lr=lr_adam, betas=(0.9, 0.95), eps=1e-8, fused=fused)]
    for o in opts:
        for g in o.param_groups:
            g["lr0"] = g["lr"]
    return opts
