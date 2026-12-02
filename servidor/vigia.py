"""Vigía local de la corrida de Arges en RunPod.

Cada --intervalo segundos ejecuta servidor/estado.py en el pod por SSH, anota el estado en --log y TERMINA en cuanto algo
pide atención, imprimiendo el evento: quien lo corre en segundo plano (Claude) despierta solo cuando hace falta.
Eventos: datos_ok, ok, caido (el script murió sin terminar), nan, eta_alta, colgado (el log de entrenamiento no avanza),
disco (≥ 90 %), inalcanzable (SSH falla --max-fallos veces seguidas), train_inicio y decaimiento (hitos para revisar).
--vistos lista los eventos ya atendidos, para no repetirlos.

Uso: python servidor/vigia.py --runpod [--vistos train_inicio,...]
     python servidor/vigia.py --host root@IP --puerto N [--clave ~/.ssh/chispa_gpu]
"""
from __future__ import annotations

import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

ESTADO = Path(__file__).with_name("estado.py")


def consultar(a):
    if a.local:  # pruebas: ejecuta estado.py en esta máquina
        cmd, entrada = [sys.executable, str(ESTADO)], None
    else:
        if a.runpod:  # destino SSH del pod registrado, consultado a la API en cada vuelta (cambia si el pod reinicia)
            sys.path.insert(0, str(ESTADO.parent))
            from runpod_pod import destino
            try:
                dst = destino()
            except SystemExit:
                return None
            if not dst:
                return None
            a.host, a.puerto = dst
        cmd = ["ssh", "-i", os.path.expanduser(a.clave), "-p", str(a.puerto), "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
               "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=15", a.host, "python3", "-"]
        entrada = ESTADO.read_text(encoding="utf-8")
    try:
        p = subprocess.run(cmd, input=entrada, capture_output=True, encoding="utf-8", errors="replace", timeout=120)
        return json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else None
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return None


def eventos(r, vistos, a):
    h = set(r.get("hechos", []))
    if "arges" in h:
        return "ok", "etapa 2 terminada (logs/arges.done)"
    if "arges_datos" in h and "datos_ok" not in vistos:
        return "datos_ok", "etapa 1 terminada: elegir UMBRAL con edu.json"
    terminada = {"datos": "arges_datos", "entrenar": "arges"}.get(r.get("etapa"))
    if r.get("script_vivo") is False and terminada and terminada not in h:
        return "caido", f"el script de la etapa {r['etapa']} no está vivo y no terminó (paso {r.get('paso')})"
    u = r.get("train_ultimo") or {}
    if any(isinstance(u.get(k), float) and not math.isfinite(u[k]) for k in ("ce", "lw", "mtp")) or \
            any(str(u.get(k)).lower() in ("nan", "inf") for k in ("ce", "lw")):
        return "nan", "pérdida no finita en el entrenamiento"
    n = r.get("train_registros", 0)
    if n >= 3 and "train_inicio" not in vistos:
        return "train_inicio", f"entrenando: {u.get('tok_s')} tok/s, eta {u.get('eta_h')} h"
    if u.get("step", 0) > 100 and (u.get("eta_h") or 0) > a.eta_max and "eta_alta" not in vistos:
        return "eta_alta", f"eta {u.get('eta_h')} h > {a.eta_max} h"
    if r.get("paso") == "a8_train" and r.get("script_vivo") and n and r.get("train_edad_s", 0) > a.colgado_min * 60 \
            and "colgado" not in vistos:
        return "colgado", f"log de entrenamiento sin cambios desde hace {r['train_edad_s'] // 60} min"
    if u.get("fase") == "dec" and "decaimiento" not in vistos:
        return "decaimiento", f"empieza el decaimiento (ventana {u.get('ctx')}), ce {u.get('ce')}"
    usado = r.get("workspace_gb")
    if usado is not None and usado >= 0.9 * a.volumen_gb and "disco" not in vistos:
        return "disco", f"/workspace ocupa {usado} GB de {a.volumen_gb} GB"
    if usado is None and (r.get("disco_pct") or 0) >= 90 and "disco" not in vistos:
        return "disco", f"disco al {r['disco_pct']} %, libres {r.get('disco_libre_gb')} GB"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host"); ap.add_argument("--puerto", type=int, default=22); ap.add_argument("--clave", default="~/.ssh/chispa_gpu")
    ap.add_argument("--intervalo", type=int, default=300); ap.add_argument("--max-fallos", type=int, default=6)
    ap.add_argument("--volumen-gb", type=float, default=150.0)
    ap.add_argument("--eta-max", type=float, default=10.0); ap.add_argument("--colgado-min", type=float, default=20)
    ap.add_argument("--vistos", default=""); ap.add_argument("--log", default=str(Path(__file__).parents[1] / "logs_servidor" / "arges_vigia.jsonl"))
    ap.add_argument("--runpod", action="store_true", help="tomar host y puerto del pod registrado por runpod_pod.py")
    ap.add_argument("--local", action="store_true"); ap.add_argument("--una", action="store_true", help="una consulta y sale")
    a = ap.parse_args()
    vistos = set(filter(None, a.vistos.split(",")))
    fallos = 0
    while True:
        r = consultar(a)
        if r is None:
            fallos += 1
            if fallos >= a.max_fallos or a.una:
                print(json.dumps({"evento": "inalcanzable", "detalle": f"{fallos} consultas SSH fallidas seguidas"}), flush=True)
                return
        else:
            fallos = 0
            with open(a.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            ev = eventos(r, vistos, a)
            if ev or a.una:
                print(json.dumps({"evento": ev[0] if ev else None, "detalle": ev[1] if ev else None, "estado": r},
                                 ensure_ascii=False), flush=True)
                return
        time.sleep(a.intervalo)


if __name__ == "__main__":
    main()
