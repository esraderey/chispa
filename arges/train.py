"""Entrenamiento de CHISPA-Arges-40M con la receta wsd_6B.

Fases por tokens vistos (todas escalan con --escala, para pruebas):
  calentamiento 0.15B + estable 4.65B  ventana 2,048; mezcla py 60 / packs 25 / sint 15; λ_MTP 0.15; pérdida plana
  decaimiento 1.20B                    ventana 4,096; packs4k 40 % (py y sint en proporción); LR lineal a 0;
                                       λ_MTP lineal a 0; pérdida ponderada (1.35 léxico, 0.25 comentarios y docstrings)
Cada ventana empieza en el inicio de un documento; máscara diagonal por documento y posiciones reiniciadas en cada uno.
Muon (lr 0.015) sobre matrices 2D, AdamW (lr 3e-4) sobre embeddings y vectores; el mismo multiplicador WSD para ambos.
Sin la corriente sint (corrida sin sintéticos), su peso pasa a py: 75/25 en el tramo estable y 60/40 en el decaimiento;
la mezcla efectiva queda en config.json. El log lleva eta_h, las horas que faltan al ritmo del último tramo.

Artefactos en --out: config.json, log.jsonl, ckpt.pt (reanudable), estable.pt (antes del decaimiento, con el estado de
los optimizadores para ramificar otros decaimientos), final.pt (con MTP; export_hf lo descarta) y fotos/paso-NNNNNN.safetensors
cada --foto-cada pasos: pesos fp32 del modelo, sin pickle, con paso, tokens y fase en los metadatos (trayectoria para
ramificar decaimientos y para medir compresión de checkpoints fuera de la corrida, p. ej. con z-space-core).
Uso: python -m arges.train --datos DATOS_ARGES --out runs/arges40m --compile [--flex] [--escala 1.0]
"""
from __future__ import annotations

import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch

from .fim import PESOS
from .modelo import Arges, Config, estructura, guardar, mascara, perdida
from .muon import optimizadores

MEZCLA_EST = {"py": 0.60, "packs": 0.25, "sint": 0.15}
MEZCLA_DEC = {"py": 0.48, "packs4k": 0.40, "sint": 0.12}


class Corriente:
    """Fragmentos de una corriente. Por defecto se cargan en RAM: en RunPod /workspace es un sistema de archivos de red y
    leer ventanas al azar con memmap añade latencia a cada paso (--memmap para no cargarlos)."""

    def __init__(self, datos: Path, nombre: str, L: int, ram: bool = True):
        bins = [b for b in sorted((datos / "tok").glob(f"{nombre}-*.bin")) if b.stat().st_size // 2 > L]
        abrir = (lambda p, t: np.fromfile(p, t)) if ram else (lambda p, t: np.memmap(p, t, "r"))
        self.t = [abrir(b, np.uint16) for b in bins]
        self.c = [abrir(b.with_suffix(".cls"), np.uint8) for b in bins]
        self.i = [np.fromfile(b.with_suffix(".idx"), np.int64) for b in bins]
        self.tokens = int(sum(len(t) for t in self.t))
        self.p = np.array([len(t) for t in self.t], float) / max(1, self.tokens)

    def ventana(self, rng, L):
        f = rng.choice(len(self.t), p=self.p)
        i = min(int(self.i[f][rng.integers(len(self.i[f]))]), len(self.t[f]) - L)
        return self.t[f][i:i + L], self.c[f][i:i + L]


SUSTITUTOS = {"sint": "py", "packs4k": "packs"}


def efectiva(mezcla, corrientes):
    """Mezcla con las corrientes que hay. Sin sintéticos su peso pasa a py (Python limpio, el sustituto más cercano), así
    los Repo-Packs conservan el 25 % y el 40 % del pliego; sin packs4k se usan los packs cortos; otra ausencia se reparte."""
    m = {}
    for k, v in mezcla.items():
        if k not in corrientes:
            k = SUSTITUTOS.get(k) if SUSTITUTOS.get(k) in corrientes else None
        if k:
            m[k] = m.get(k, 0) + v
    s = sum(m.values())
    return {k: v / s for k, v in m.items()}


def lote(corrientes, mezcla, rng, B, ctx):
    nombres = list(mezcla); p = np.array([mezcla[n] for n in nombres])
    t, c = zip(*(corrientes[nombres[rng.choice(len(nombres), p=p)]].ventana(rng, ctx + 1) for _ in range(B)))
    t = torch.from_numpy(np.stack(t).astype(np.int64)); c = torch.from_numpy(np.stack(c).astype(np.int64))
    return t[:, :-1], t[:, 1:], c[:, 1:]


def foto(model, path: Path, meta: dict):
    """Pesos fp32 del modelo en safetensors (escritura atómica). La cabeza está atada: no hay tensores compartidos."""
    from safetensors.torch import save_file
    sd = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    save_file(sd, str(tmp), metadata={k: str(v) for k, v in meta.items()})
    tmp.replace(path)


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # en el pod el código llega empaquetado: servidor/runpod_pod.py subir deja CODIGO.txt
        c = Path(__file__).resolve().parents[1] / "CODIGO.txt"
        return c.read_text(encoding="utf-8").strip() if c.exists() else "sin-git"


def entrenar(a):
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    datos, out = Path(a.datos), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from .tok import cargar
    tk = cargar(datos)
    c = Config(vocab=tk.get_vocab_size(with_added_tokens=True), d=a.d, n_layer=a.layers, n_head=a.heads, n_kv=a.kv,
               hd=a.hd, ffn=a.ffn, ctx=max(a.ctx_est, a.ctx_dec), mtp=a.lam_mtp > 0, eot=tk.token_to_id("<|endoftext|>"))
    model = Arges(c).to(dev)
    modo_att = "flex" if a.flex and dev == "cuda" else "sdpa"
    opts = optimizadores(model, a.lr_muon, a.lr_adam, a.wd_muon, a.wd_adam)
    fwd = torch.compile(model) if a.compile and dev == "cuda" else model
    bt = a.batch_tokens
    steps = max(2, math.ceil(a.tokens * a.escala / bt))
    w_steps = max(1, round(a.warm * a.escala / bt)); d0 = steps - max(1, round(a.decay * a.escala / bt))
    t_carga = time.time()
    corrientes = {n: Corriente(datos, n, max(a.ctx_est, a.ctx_dec) + 1, ram=not a.memmap) for n in ("py", "packs", "packs4k", "sint")}
    print(f"fragmentos {'en memmap' if a.memmap else 'cargados en RAM'} en {time.time() - t_carga:.0f} s", flush=True)
    corrientes = {n: v for n, v in corrientes.items() if v.tokens}
    assert corrientes, "sin fragmentos: python -m arges.fragmentos ..."
    m_est, m_dec = efectiva(MEZCLA_EST, corrientes), efectiva(MEZCLA_DEC, corrientes)
    pesos = torch.tensor(PESOS, device=dev) if a.ponderar else None
    cfg = {**vars(a), "commit": commit(), "config": c.__dict__, "params_exportables": model.n_params(),
           "params_con_mtp": model.n_params(False), "steps": steps, "warm_steps": w_steps, "decay_desde": d0,
           "atencion": modo_att, "mezcla_estable": m_est, "mezcla_decaimiento": m_dec,
           "tokens_por_corriente": {n: v.tokens for n, v in corrientes.items()},
           "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "torch": torch.__version__}
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    print(json.dumps({k: cfg[k] for k in ("params_exportables", "steps", "decay_desde", "atencion", "mezcla_estable",
                                          "tokens_por_corriente")}), flush=True)

    rng = np.random.default_rng(a.seed); start = 0
    ckp = out / "ckpt.pt"
    if ckp.exists():  # reanudación exacta: modelo, optimizadores y estado del generador de lotes
        ck = torch.load(ckp, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); [o.load_state_dict(s) for o, s in zip(opts, ck["opts"])]
        rng.bit_generator.state = ck["rng"]; start = ck["step"] + 1
        print(f"reanudo en el paso {start}", flush=True)

    freno = None
    if a.freno:
        sys.path.insert(0, a.freno)
        from frenotermico import FrenoEnProceso
        freno = FrenoEnProceso(traza=str(out / "freno.csv")); freno.monitor.iniciar()

    fotos = out / "fotos"
    if a.foto_cada:
        fotos.mkdir(exist_ok=True)
    log = open(out / "log.jsonl", "a")
    t0 = tlast = time.time(); ultimo_ck = time.time(); toks = 0
    model.train()
    for step in range(start, steps):
        dec = step >= d0
        ctx, micro = (a.ctx_dec, a.micro_dec) if dec else (a.ctx_est, a.micro_est)
        accum = max(1, bt // (ctx * micro))
        mult = (step + 1) / w_steps if step < w_steps else (1.0 if not dec else (steps - step) / (steps - d0))
        lam = a.lam_mtp * (1.0 if not dec else (steps - step - 1) / (steps - d0))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * mult
        tot = {}
        for _ in range(accum):
            x, y, cy = (t.to(dev, non_blocking=True) for t in lote(corrientes, m_dec if dec else m_est, rng, micro, ctx))
            pos, doc = estructura(x, c.eot)
            mask = mascara(doc, modo_att)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                h = fwd(x, pos, mask)
                loss, partes = perdida(model, h, x, y, cy, pesos if dec else None, lam)
            (loss / accum).backward()
            for k, v in partes.items():
                tot[k] = tot.get(k, 0.0) + v / accum
            toks += micro * ctx
            if freno:
                freno.paso()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
        model.zero_grad(set_to_none=True)
        if step % a.log_every == 0 or step == steps - 1 or step == d0:
            dt = time.time() - tlast; tlast = time.time()
            rec = {"step": step, "tokens": (step + 1) * bt, "fase": "dec" if dec else ("warm" if step < w_steps else "est"),
                   "ctx": ctx, "mult": round(mult, 4), "lam_mtp": round(lam, 4), **{k: round(v, 4) for k, v in tot.items()},
                   "gnorm": round(float(gn), 3), "tok_s": round(toks / max(dt, 1e-9)), "t": round(time.time() - t0, 1),
                   "eta_h": round((steps - step - 1) * bt / max(toks / max(dt, 1e-9), 1) / 3600, 2)}
            toks = 0
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
        if step == d0 - 1:
            guardar(model, out / "estable.pt", {"step": step, "tokens": (step + 1) * bt,
                                                 "opts": [o.state_dict() for o in opts], "rng": rng.bit_generator.state})
        if a.foto_cada and (step + 1) % a.foto_cada == 0:
            foto(model, fotos / f"paso-{step + 1:06d}.safetensors",
                 {"paso": step + 1, "tokens": (step + 1) * bt, "fase": "dec" if dec else "est", "commit": cfg["commit"],
                  "config": json.dumps(c.__dict__)})
        if a.ckpt_min and time.time() - ultimo_ck > a.ckpt_min * 60:
            torch.save({"model": model.state_dict(), "opts": [o.state_dict() for o in opts], "step": step,
                        "rng": rng.bit_generator.state}, ckp)
            ultimo_ck = time.time()
    guardar(model, out / "final.pt", {"step": steps, "tokens": steps * bt})
    if ckp.exists():
        ckp.unlink()
    print("fin", flush=True)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--tokens", type=float, default=6.0e9); ap.add_argument("--warm", type=float, default=0.15e9)
    ap.add_argument("--decay", type=float, default=1.2e9); ap.add_argument("--escala", type=float, default=1.0)
    ap.add_argument("--batch-tokens", type=int, default=262144)
    ap.add_argument("--ctx-est", type=int, default=2048); ap.add_argument("--ctx-dec", type=int, default=4096)
    ap.add_argument("--micro-est", type=int, default=32); ap.add_argument("--micro-dec", type=int, default=16)
    ap.add_argument("--lr-muon", type=float, default=0.015); ap.add_argument("--lr-adam", type=float, default=3e-4)
    ap.add_argument("--wd-muon", type=float, default=0.01); ap.add_argument("--wd-adam", type=float, default=0.05)
    ap.add_argument("--lam-mtp", type=float, default=0.15); ap.add_argument("--no-ponderar", dest="ponderar", action="store_false")
    ap.add_argument("--d", type=int, default=384); ap.add_argument("--layers", type=int, default=20)
    ap.add_argument("--heads", type=int, default=8); ap.add_argument("--kv", type=int, default=2)
    ap.add_argument("--hd", type=int, default=64); ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--compile", action="store_true"); ap.add_argument("--flex", action="store_true")
    ap.add_argument("--freno", default=""); ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--ckpt-min", type=float, default=20)
    ap.add_argument("--foto-cada", type=int, default=1000, help="pasos entre fotos del modelo (0 = ninguna)")
    ap.add_argument("--memmap", action="store_true", help="leer los fragmentos con memmap en vez de cargarlos en RAM")
    return ap


def main():
    entrenar(parser().parse_args())


if __name__ == "__main__":
    main()
