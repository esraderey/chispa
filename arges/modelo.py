"""CHISPA-Arges-40M: arquitectura Qwen3 (GQA 8/2, QK-Norm, head_dim 64) con cabezal MTP desechable.

Los nombres de parámetros son los de Qwen3ForCausalLM sin el prefijo "model.", así que la exportación es una copia sin
permutaciones (RoPE en mitades, rotate_half, como en Hugging Face). En entrenamiento la atención lleva máscara diagonal
por documento (FlexAttention compilada en Linux; SDPA con máscara densa en otro caso) y las posiciones RoPE se reinician
en cada documento, igual que en inferencia, donde cada prompt empieza en la posición 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

PARAMS_ARGES_40M = 39_733_120  # únicos, sin MTP: 6,291,456 + 20 × 1,672,064 + 384


@dataclass
class Config:
    vocab: int = 16384
    d: int = 384
    n_layer: int = 20
    n_head: int = 8
    n_kv: int = 2
    hd: int = 64
    ffn: int = 1024
    ctx: int = 4096
    theta: float = 100000.0
    eps: float = 1e-6
    mtp: bool = True     # cabezal auxiliar t+2; se descarta al exportar
    eot: int = 0         # id de <|endoftext|>: frontera de documento


class RMSNorm(nn.Module):
    """Como Qwen3RMSNorm: normaliza en fp32 y escala en el tipo de la entrada."""

    def __init__(self, d, eps=1e-6):
        super().__init__(); self.weight = nn.Parameter(torch.ones(d)); self.eps = eps

    def forward(self, x):
        xf = x.float()
        return self.weight.to(x.dtype) * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)


def tabla_rope(n, hd, theta):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.int64).float() / hd))
    e = torch.outer(torch.arange(n, dtype=torch.float32), inv)
    e = torch.cat((e, e), -1)
    return e.cos(), e.sin()


def rotar(x, cos, sin):  # x: B,H,T,hd; cos, sin: B,1,T,hd
    x1, x2 = x.chunk(2, -1)
    return x * cos + torch.cat((-x2, x1), -1) * sin


_flex = None


def atender(q, k, v, mask):
    """mask: None (causal), BlockMask (FlexAttention) o tensor booleano B×1×T×T (SDPA)."""
    if mask is not None and not isinstance(mask, torch.Tensor):
        global _flex
        if _flex is None:
            from torch.nn.attention.flex_attention import flex_attention
            _flex = torch.compile(flex_attention, dynamic=False)
        return _flex(q, k, v, block_mask=mask, enable_gqa=True)
    r = q.shape[1] // k.shape[1]
    if r > 1:
        k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
    if mask is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class Atencion(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.d, c.n_head * c.hd, bias=False)
        self.k_proj = nn.Linear(c.d, c.n_kv * c.hd, bias=False)
        self.v_proj = nn.Linear(c.d, c.n_kv * c.hd, bias=False)
        self.o_proj = nn.Linear(c.n_head * c.hd, c.d, bias=False)
        self.q_norm = RMSNorm(c.hd, c.eps); self.k_norm = RMSNorm(c.hd, c.eps)

    def forward(self, x, cos, sin, mask):
        B, T, _ = x.shape; c = self.c
        q = self.q_norm(self.q_proj(x).view(B, T, c.n_head, c.hd)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, c.n_kv, c.hd)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, c.n_kv, c.hd).transpose(1, 2)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        y = atender(rotar(q, cos, sin), rotar(k, cos, sin), v, mask)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, d, ffn):
        super().__init__()
        self.gate_proj = nn.Linear(d, ffn, bias=False); self.up_proj = nn.Linear(d, ffn, bias=False)
        self.down_proj = nn.Linear(ffn, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Bloque(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.input_layernorm = RMSNorm(c.d, c.eps); self.self_attn = Atencion(c)
        self.post_attention_layernorm = RMSNorm(c.d, c.eps); self.mlp = MLP(c.d, c.ffn)

    def forward(self, x, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class MTP(nn.Module):
    """Bloque residual ligero (sin atención): [norm(h_i); norm(emb(t_{i+1}))] → d → +SwiGLU → norm; cabeza atada → t_{i+2}."""

    def __init__(self, c: Config):
        super().__init__()
        self.nh = RMSNorm(c.d, c.eps); self.ne = RMSNorm(c.d, c.eps)
        self.proj = nn.Linear(2 * c.d, c.d, bias=False)
        self.n = RMSNorm(c.d, c.eps); self.mlp = MLP(c.d, c.ffn); self.nf = RMSNorm(c.d, c.eps)

    def forward(self, h, e):
        m = self.proj(torch.cat((self.nh(h), self.ne(e)), -1))
        return self.nf(m + self.mlp(self.n(m)))


class Arges(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c.vocab, c.d)
        self.layers = nn.ModuleList(Bloque(c) for _ in range(c.n_layer))
        self.norm = RMSNorm(c.d, c.eps)
        if c.mtp:
            self.mtp = MTP(c)
        cos, sin = tabla_rope(c.ctx, c.hd, c.theta)
        self.register_buffer("cos", cos, persistent=False); self.register_buffer("sin", sin, persistent=False)
        for n, p in self.named_parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=0.02)
        for l in self.layers:  # escala de las proyecciones de salida a la residual
            nn.init.normal_(l.self_attn.o_proj.weight, std=0.02 / math.sqrt(2 * c.n_layer))
            nn.init.normal_(l.mlp.down_proj.weight, std=0.02 / math.sqrt(2 * c.n_layer))

    def n_params(self, exportable=True):
        """Parámetros únicos (la cabeza está atada a embed_tokens); exportable=True excluye el cabezal MTP."""
        return sum(p.numel() for n, p in self.named_parameters() if not (exportable and n.startswith("mtp.")))

    def forward(self, idx, pos=None, mask=None):
        """Devuelve la residual final antes de la norma (la usa MTP). pos: B×T (None = 0..T-1)."""
        T = idx.shape[1]
        if pos is None:
            cos, sin = self.cos[:T][None, None], self.sin[:T][None, None]
        else:
            cos, sin = self.cos[pos].unsqueeze(1), self.sin[pos].unsqueeze(1)
        x = self.embed_tokens(idx)
        for l in self.layers:
            x = l(x, cos, sin, mask)
        return x

    def logits(self, h):
        return self.norm(h) @ self.embed_tokens.weight.t()


# ---------------------------------------------------------------- empaquetado por documentos
def estructura(idx, eot):
    """Posiciones reiniciadas tras cada <|endoftext|> e id de documento (el EOT pertenece al documento que cierra)."""
    B, T = idx.shape
    ar = torch.arange(T, device=idx.device).expand(B, T)
    tras = torch.zeros_like(idx, dtype=torch.bool); tras[:, 1:] = idx[:, :-1] == eot
    doc = tras.long().cumsum(1)
    inicio = torch.where(tras, ar, torch.zeros_like(ar)).cummax(1).values
    return ar - inicio, doc


def mascara(doc, modo="sdpa"):
    """Máscara causal diagonal por documento. En modo sdpa devuelve None si no hay fronteras (camino causal rápido)."""
    B, T = doc.shape
    if modo == "flex":
        from torch.nn.attention.flex_attention import create_block_mask

        def mm(b, h, q, k):
            return (q >= k) & (doc[b, q] == doc[b, k])
        return create_block_mask(mm, B, None, T, T, device=doc.device)
    if not bool((doc[:, -1] != doc[:, 0]).any()):
        return None
    causal = torch.ones(T, T, dtype=torch.bool, device=doc.device).tril()
    return (causal & (doc[:, :, None] == doc[:, None, :])).unsqueeze(1)


# ---------------------------------------------------------------- pérdidas
def ce_tokens(hn, w, y, trozo=8192):
    """Entropía cruzada por token con la cabeza atada, por trozos (logits en fp32). hn: N×d normalizado; y: N."""
    out = []
    for i in range(0, hn.shape[0], trozo):
        out.append(F.cross_entropy((hn[i:i + trozo] @ w.t()).float(), y[i:i + trozo], reduction="none"))
    return torch.cat(out)


def perdida(model, h, x, y, cls=None, pesos=None, lam_mtp=0.0):
    """h: residual final (B×T×d); x, y: B×T; cls: clase léxica de cada objetivo (B×T) o None; pesos: tensor por clase.

    La predicción desde un <|endoftext|> (que cruzaría al documento siguiente) no cuenta. Devuelve (pérdida, partes):
    ce = entropía media sin ponderar (comparable entre fases), lw = la ponderada que se optimiza, mtp = la auxiliar t+2.
    """
    c = model.c; E = model.embed_tokens.weight; d = h.shape[-1]
    val = (x != c.eot).reshape(-1).float()
    ce = ce_tokens(model.norm(h).reshape(-1, d), E, y.reshape(-1))
    plana = (ce * val).sum() / val.sum().clamp(min=1)
    if cls is not None and pesos is not None:
        w = val * pesos[cls.reshape(-1).long()]
        loss = (ce * w).sum() / w.sum().clamp(min=1e-6)
    else:
        loss = plana
    partes = {"ce": plana.item(), "lw": loss.item()}
    if lam_mtp > 0 and c.mtp:
        hm = model.mtp(h[:, :-1], model.embed_tokens(y[:, :-1]))
        vm = ((x[:, :-1] != c.eot) & (y[:, :-1] != c.eot)).reshape(-1).float()
        cm = ce_tokens(hm.reshape(-1, d), E, y[:, 1:].reshape(-1))
        lm = (cm * vm).sum() / vm.sum().clamp(min=1)
        loss = loss + lam_mtp * lm
        partes["mtp"] = lm.item()
    return loss, partes


# ---------------------------------------------------------------- persistencia
def guardar(model, path, extra=None):
    torch.save({"config": asdict(model.c), "model": model.state_dict(), **(extra or {})}, path)


def cargar_modelo(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = Arges(Config(**ck["config"])); m.load_state_dict(ck["model"]); return m.to(device), ck
