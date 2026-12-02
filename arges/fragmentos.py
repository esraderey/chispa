"""Fragmentos de entrenamiento por corriente: tokens (.bin, uint16), clase léxica del token (.cls, uint8) e inicio de
cada documento (.idx, int64). Cada documento termina en <|endoftext|>.

Corrientes:
  py      archivos sueltos; FIM 25 % PSM + 25 % SPM acotados a 5,500 caracteres para caber en la ventana de 2,048
  packs   Repo-Packs de hasta 6,000 caracteres (ventana de 2,048: calentamiento y estable)
  packs4k Repo-Packs de hasta 12,000 caracteres (ventana de 4,096: decaimiento)
  sint    sintéticos verificados por ejecución (DATOS/sint/*.jsonl, de arges.sintetico)
Todas pasan por el descontaminador (copias de archivos retenidos y huellas de HumanEval+/MBPP+).

Uso: python -m arges.fragmentos --datos DATOS_ARGES --corriente py [--umbral-edu 2.5] [--procs 8] [--seed 1337]
"""
from __future__ import annotations

import argparse, collections, gzip, json, math, random
from array import array
from pathlib import Path

import numpy as np

CHARS_PACK = {"packs": 6000, "packs4k": 12000}


def _jsonl(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def _trabajo(args):
    p, datos, corriente, seed, umbral, k = args
    from .corpus import Descontaminador
    from .fim import codificar, documento
    from .paquetes import paquetes
    from .tok import cargar
    tk = cargar(datos); desc = Descontaminador(datos)
    rng = random.Random(f"{seed}-{corriente}-{Path(p).name}")
    ids, cls, inicios = array("H"), bytearray(), array("q")
    st = collections.Counter()

    def add(segs, tipo):
        t, c = codificar(tk, segs)
        inicios.append(len(ids)); ids.extend(t); cls.extend(c.tobytes()); st[tipo] += 1

    for r in _jsonl(p):
        if corriente == "sint":
            r = {"repo": "sint", "files": [{"path": "sint.py", "content": r["content"], "ast": r["ast"]}]}
        files = []
        for f in r["files"]:
            m = desc.motivo(f)
            if m:
                st[m] += 1
            else:
                files.append(f)
        try:
            if corriente in ("py", "sint"):
                for f in files:
                    if corriente == "py" and umbral is not None and f.get("edu", math.inf) < umbral:
                        st["edu_bajo"] += 1; continue
                    add(*documento(f["content"], rng))
            else:
                for segs, tipo in paquetes({"repo": r["repo"], "files": files}, rng, max_chars=CHARS_PACK[corriente]):
                    add(segs, tipo)
        except Exception:  # se cuenta en el manifiesto; lo ya añadido del repositorio se conserva
            st["excepcion"] += 1
    out = Path(datos) / "tok"
    if ids:
        np.frombuffer(ids, dtype=np.uint16).tofile(out / f"{corriente}-{k:03d}.bin")
        np.frombuffer(bytes(cls), dtype=np.uint8).tofile(out / f"{corriente}-{k:03d}.cls")
        np.frombuffer(inicios, dtype=np.int64).tofile(out / f"{corriente}-{k:03d}.idx")
    st["tokens"] = len(ids); st["documentos"] = len(inicios)
    st.update({f"tokens_clase_{c}": int(v) for c, v in enumerate(np.bincount(np.frombuffer(bytes(cls), np.uint8), minlength=3))})
    return st


def _fusionar_pequenos(tok: Path, corriente: str, minimo: int = 1 << 20):
    """Une los fragmentos de menos de `minimo` tokens en uno (una ventana no puede cruzar fragmentos)."""
    peq = [b for b in sorted(tok.glob(f"{corriente}-*.bin")) if b.stat().st_size // 2 < minimo]
    if len(peq) < 2:
        return
    t, c, i, n = [], [], [], 0
    for b in peq:
        t.append(np.fromfile(b, np.uint16)); c.append(np.fromfile(b.with_suffix(".cls"), np.uint8))
        i.append(np.fromfile(b.with_suffix(".idx"), np.int64) + n); n += len(t[-1])
        for s in (".bin", ".cls", ".idx"):
            b.with_suffix(s).unlink()
    for arr, s in ((t, ".bin"), (c, ".cls"), (i, ".idx")):
        np.concatenate(arr).tofile(tok / f"{corriente}-900{s}")


def construir(datos: Path, corriente: str, seed: int, umbral, procs: int):
    from multiprocessing import Pool
    datos = Path(datos); (datos / "tok").mkdir(exist_ok=True)
    for viejo in (datos / "tok").glob(f"{corriente}-*.*"):
        viejo.unlink()
    entradas = sorted((datos / "sint").glob("*.jsonl")) if corriente == "sint" else sorted((datos / "repos").glob("train-*.jsonl.gz"))
    assert entradas, f"sin entradas para {corriente}"
    tareas = [(p, datos, corriente, seed, umbral, k) for k, p in enumerate(entradas)]
    with Pool(min(procs, len(tareas))) as pool:
        st = sum(pool.imap_unordered(_trabajo, tareas), collections.Counter())
    _fusionar_pequenos(datos / "tok", corriente)
    res = {"corriente": corriente, "seed": seed, "umbral_edu": umbral, **dict(sorted(st.items()))}
    json.dump(res, open(datos / "tok" / f"{corriente}.json", "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True); ap.add_argument("--corriente", required=True, choices=["py", "packs", "packs4k", "sint"])
    ap.add_argument("--seed", type=int, default=1337); ap.add_argument("--umbral-edu", type=float); ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    construir(Path(a.datos), a.corriente, a.seed, a.umbral_edu, a.procs)


if __name__ == "__main__":
    main()
