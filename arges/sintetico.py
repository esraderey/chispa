"""Python sintético verificado por ejecución (15 % de la mezcla de Arges).

Este módulo solo VERIFICA: qué modelo genera los ejemplos (y la licencia de sus salidas) es una decisión pendiente.
Entrada: JSONL con {"code": str, "tests": str}. Cada registro se ejecuta en un proceso aparte (python -I, directorio
temporal, entorno mínimo, límite de tiempo; en Linux también límites de memoria y CPU) y se conserva solo si parsea, pasa
los filtros del corpus y su código + pruebas termina con código 0. Ejecuta código ajeno: córrelo en un contenedor desechable.

Uso: python -m arges.sintetico verificar --entrada gen.jsonl --datos DATOS_ARGES [--procs 8] [--timeout 10]
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path


def _limites():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))


def ejecutar(code: str, tests: str, timeout: float) -> bool:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "prueba.py"
        p.write_text(code + "\n\n" + tests + "\n", encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            r = subprocess.run([sys.executable, "-I", str(p)], cwd=d, env=env, capture_output=True, timeout=timeout,
                               preexec_fn=_limites if os.name == "posix" else None)
        except subprocess.TimeoutExpired:
            return False
        return r.returncode == 0


def _verifica(args):
    rec, timeout = args
    from .corpus import filtrar
    motivo, src, h = filtrar("sint.py", rec.get("code", ""), "mit")
    if motivo:
        return motivo, None
    if not rec.get("tests") or not ejecutar(src, rec["tests"], timeout):
        return "falla_pruebas", None
    return None, {"content": src, "ast": h}


def verificar(entrada: Path, datos: Path, procs: int, timeout: float):
    from collections import Counter
    from multiprocessing import Pool
    recs = [json.loads(l) for l in open(entrada, encoding="utf-8") if l.strip()]
    (datos / "sint").mkdir(parents=True, exist_ok=True)
    out = datos / "sint" / f"verificado-{entrada.stem}.jsonl"
    st = Counter()
    with Pool(procs) as pool, open(out, "w", encoding="utf-8") as f:
        for motivo, r in pool.imap(_verifica, [(r, timeout) for r in recs], chunksize=8):
            st[motivo or "aceptado"] += 1
            if r:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(dict(st)), "->", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--entrada", required=True); ap.add_argument("--datos", required=True)
    ap.add_argument("--procs", type=int, default=8); ap.add_argument("--timeout", type=float, default=10)
    a = ap.parse_args()
    if a.cmd == "verificar":
        verificar(Path(a.entrada), Path(a.datos), a.procs, a.timeout)


if __name__ == "__main__":
    main()
