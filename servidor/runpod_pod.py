"""Pod de RunPod para Arges-40M: guardar la clave, ver precios, crear, subir el código, lanzar, traer resultados y parar.

La clave de la API se lee de la variable RUNPOD_API_KEY o de ~/.runpod/api_key (la escribe `guardar-clave`, que la pide
sin eco). Nunca se imprime ni va en una URL: viaja solo en la cabecera Authorization de la API REST v2
(https://api.runpod.io/v2). Las órdenes que gastan dinero o borran (crear, parar, borrar) no hacen nada sin --si.
El pod creado queda anotado en servidor_artefactos/arges_pod.json (fuera de git).

  python servidor/runpod_pod.py guardar-clave            # pide la clave sin eco, la guarda y la prueba (solo lectura)
  python servidor/runpod_pod.py catalogo                 # GPUs H100, precio por hora y disponibilidad
  python servidor/runpod_pod.py crear --gpu ID [--si]    # sin --si muestra el cuerpo de la petición y no crea nada
  python servidor/runpod_pod.py estado [--esperar]       # estado, coste/h, tiempo encendido, SSH directo
  python servidor/runpod_pod.py subir                    # empaqueta el árbol de trabajo y lo copia a /workspace/chispa-lab
  python servidor/runpod_pod.py lanzar datos|entrenar [--umbral X]
  python servidor/runpod_pod.py traer                    # resultados a servidor_artefactos/arges/
  python servidor/runpod_pod.py parar --si | borrar --si # parar conserva el volumen; borrar lo destruye (irreversible)
"""
from __future__ import annotations

import argparse, getpass, hashlib, io, json, os, subprocess, sys, tarfile, time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://api.runpod.io/v2"
RAIZ = Path(__file__).resolve().parents[1]
ARCHIVO_CLAVE = Path.home() / ".runpod" / "api_key"
REGISTRO = RAIZ / "servidor_artefactos" / "arges_pod.json"
CLAVE_SSH = Path.home() / ".ssh" / "chispa_gpu"
IMAGEN = "runpod/pytorch:2.2.0-cu1281-torch280-ubuntu2404"
A_SUBIR = ["arges", "chispa", "servidor", "tests", "ARGES.md", "README.md", "LICENSE", ".gitignore"]


# ---------------------------------------------------------------- clave y API
def clave() -> str:
    k = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not k and ARCHIVO_CLAVE.exists():
        k = ARCHIVO_CLAVE.read_text(encoding="utf-8").strip()
    if not k:
        sys.exit("sin clave: ejecuta  python servidor/runpod_pod.py guardar-clave  (o define RUNPOD_API_KEY)")
    return k


def llamar(metodo, ruta, cuerpo=None, query=None, k=None):
    url = API + ruta + ("?" + urlencode(query) if query else "")
    req = Request(url, method=metodo, data=None if cuerpo is None else json.dumps(cuerpo).encode(),
                  headers={"Authorization": f"Bearer {k or clave()}", "Content-Type": "application/json",
                           "Accept": "application/json", "User-Agent": "arges-runpod/1"})
    for intento in range(4):
        try:
            with urlopen(req, timeout=60) as r:
                datos = r.read()
                return r.status, (json.loads(datos) if datos else None)
        except HTTPError as e:
            if e.code == 429 and intento < 3:
                time.sleep(int(e.headers.get("Retry-After", "5"))); continue
            raise SystemExit(f"RunPod {metodo} {ruta}: HTTP {e.code}: {e.read().decode(errors='replace')[:800]}")
        except URLError as e:
            if intento < 3:
                time.sleep(5); continue
            raise SystemExit(f"RunPod {metodo} {ruta}: {e.reason}")


def lista(d):
    if isinstance(d, list):
        return d
    return next((v for v in (d or {}).values() if isinstance(v, list)), [])


def guardar_clave(_):
    k = getpass.getpass("Clave de la API de RunPod (no se muestra): ").strip()
    if not k:
        sys.exit("clave vacía")
    llamar("GET", "/catalog/gpus", query={"include": "AVAILABILITY", "product": "POD", "count": 1}, k=k)
    ARCHIVO_CLAVE.parent.mkdir(parents=True, exist_ok=True)
    ARCHIVO_CLAVE.write_text(k + "\n", encoding="utf-8")
    if os.name == "nt":  # solo el usuario actual puede leerla
        subprocess.run(["icacls", str(ARCHIVO_CLAVE), "/inheritance:r", "/grant:r", f"{os.environ['USERNAME']}:F"],
                       capture_output=True)
    else:
        ARCHIVO_CLAVE.chmod(0o600)
    print(f"clave válida y guardada en {ARCHIVO_CLAVE}")


# ---------------------------------------------------------------- catálogo y pod
def catalogo(a):
    _, d = llamar("GET", "/catalog/gpus", query={"include": "AVAILABILITY", "product": "POD", "count": 1, "cloud": a.cloud})
    filas = []
    for g in lista(d):
        texto = json.dumps(g)
        if a.filtro.lower() not in texto.lower():
            continue
        precio = (g.get("price") or {}).get(a.cloud.lower())
        filas.append((g.get("id"), g.get("displayName") or g.get("name"), g.get("memoryInGb"), precio, g.get("availability")))
    for f in sorted(filas, key=lambda f: (f[3] is None, f[3] or 0)):
        print(f"{f[0]!s:32} {f[1]!s:28} {f[2]!s:>4} GB  {f[3]!s:>6} USD/h  disponibilidad {f[4]}")
    if not filas:
        print(f"ninguna GPU con «{a.filtro}» en {a.cloud}")


def registro():
    if not REGISTRO.exists():
        sys.exit("no hay pod registrado (python servidor/runpod_pod.py crear ...)")
    return json.loads(REGISTRO.read_text(encoding="utf-8"))


def pod():
    _, p = llamar("GET", f"/pods/{registro()['id']}")
    return p


def destino(p=None):
    """(usuario@host, puerto) del SSH directo, o None si el pod aún no lo expone."""
    p = p or pod()
    if p.get("status") != "RUNNING":
        return None
    d = (p.get("ssh") or {}).get("direct") or {}
    if d.get("host") and d.get("port"):
        return f"{d.get('username') or 'root'}@{d['host']}", int(d["port"])
    for m in ((p.get("runtime") or {}).get("ports") or []):
        if m.get("private") == 22 and m.get("public") and m.get("ip"):
            return f"root@{m['ip']}", int(m["public"])
    return None


def crear(a):
    if REGISTRO.exists() and not a.otro:
        sys.exit(f"ya hay un pod registrado en {REGISTRO}; usa estado/borrar, o --otro para crear otro")
    pub = CLAVE_SSH.with_suffix(".pub").read_text(encoding="utf-8").strip()
    cuerpo = {"name": a.nombre, "image": a.imagen, "cloud": a.cloud, "disk": a.disco,
              "gpu": {"id": a.gpu, "count": 1, "minVcpuCountPerGpu": a.vcpu, "minRamPerGpu": a.ram},
              "mounts": {"persistent": {"size": a.volumen, "path": "/workspace"}},
              "ports": ["22/tcp"], "env": {"PUBLIC_KEY": pub}}
    print(json.dumps(cuerpo, indent=1))
    if not a.si:
        print("(en seco: añade --si para crear el pod; empieza a cobrar al arrancar)")
        return
    _, p = llamar("POST", "/pods", cuerpo)
    REGISTRO.parent.mkdir(parents=True, exist_ok=True)
    reg = {"id": p.get("id"), "nombre": a.nombre, "gpu": a.gpu, "cloud": a.cloud, "coste_h": p.get("cost"),
           "creado": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "imagen": a.imagen}
    REGISTRO.write_text(json.dumps(reg, indent=1), encoding="utf-8")
    print(json.dumps(reg, indent=1))


def estado(a):
    t0 = time.time()
    while True:
        p = pod(); dst = destino(p)
        rt = p.get("runtime") or {}
        info = {"id": p.get("id"), "status": p.get("status"), "coste_h": p.get("cost"), "uptime_h": round((rt.get("uptime") or 0) / 3600, 2),
                "ssh": f"ssh -i {CLAVE_SSH} -p {dst[1]} {dst[0]}" if dst else None}
        if not a.esperar or dst or time.time() - t0 > 1500 or p.get("status") in ("ERROR", "TERMINATED", "EXITED"):
            print(json.dumps(info, indent=1)); return info
        time.sleep(15)


def accion(a, cual):
    reg = registro()
    if not a.si:
        sys.exit(f"{cual}: añade --si (parar conserva el volumen y cobra solo el disco; borrar destruye el pod y su volumen)")
    if cual == "borrar":
        llamar("DELETE", f"/pods/{reg['id']}")
        REGISTRO.rename(REGISTRO.with_name(f"arges_pod_borrado_{reg['id']}.json"))
        print("pod borrado")
    else:
        _, p = llamar("POST", f"/pods/{reg['id']}/action", {"action": "stop" if cual == "parar" else "start"})
        print(json.dumps({"id": p.get("id"), "status": p.get("status")}))


# ---------------------------------------------------------------- SSH
def ssh_base(dst=None):
    return ["-i", str(CLAVE_SSH), "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ServerAliveInterval=15"]


def ssh(cmd, entrada=None, timeout=600):
    dst = destino()
    if not dst:
        sys.exit("el pod no expone SSH todavía (python servidor/runpod_pod.py estado --esperar)")
    r = subprocess.run(["ssh", *ssh_base(dst), "-p", str(dst[1]), dst[0], cmd], input=entrada, capture_output=True, timeout=timeout)
    return r


def paquete():
    base = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ, capture_output=True, text=True).stdout.strip()
    sucio = bool(subprocess.run(["git", "status", "--porcelain", "--", *A_SUBIR], cwd=RAIZ, capture_output=True, text=True).stdout.strip())
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for nombre in A_SUBIR:
            tar.add(RAIZ / nombre, arcname=nombre, filter=lambda t: None if "__pycache__" in t.name or t.name.endswith(".pyc") else t)
    datos = buf.getvalue()
    return datos, f"{base or 'sin-git'}{'+cambios' if sucio else ''} sha256:{hashlib.sha256(datos).hexdigest()[:16]}"


def subir(a):
    """Empaqueta el árbol de trabajo (con cambios sin commit) y lo extrae en /workspace/chispa-lab. CODIGO.txt anota
    el commit base, si había cambios y el sha256 del paquete, para que la corrida sea trazable sin publicar nada."""
    datos, sello = paquete()
    r = ssh(f"mkdir -p /workspace/chispa-lab/logs && tar -xzf - -C /workspace/chispa-lab && echo '{sello}' > /workspace/chispa-lab/CODIGO.txt"
            " && cat /workspace/chispa-lab/CODIGO.txt", entrada=datos)
    if r.returncode:
        sys.exit(f"subida fallida: {r.stderr.decode(errors='replace')[-800:]}")
    print(f"código subido ({len(datos) / 1e6:.2f} MB): {r.stdout.decode().strip()}")


def lanzar(a):
    if a.etapa == "entrenar" and not a.umbral:
        sys.exit("lanzar entrenar necesita --umbral (un número o ninguno)")
    env = f"UMBRAL={a.umbral} " if a.etapa == "entrenar" else ""
    # subshell con setsid: si el & cubriera toda la cadena, la sesión SSH esperaría a que terminara
    cmd = (f"cd /workspace/chispa-lab && mkdir -p logs && ({env}setsid nohup bash servidor/arges_{a.etapa}.sh "
           f"> logs/arges_{a.etapa}.out 2>&1 < /dev/null &) ; sleep 3; tail -3 logs/arges_{a.etapa}.out")
    r = ssh(cmd, timeout=60)
    print(r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")[-400:])


def traer(a):
    dst = destino()
    if not dst:
        sys.exit("el pod no expone SSH")
    local = RAIZ / "servidor_artefactos" / "arges"; local.mkdir(parents=True, exist_ok=True)
    rutas = ["/workspace/hf/chispa-arges-40m-python", "/workspace/chispa-lab/res/arges", "/workspace/chispa-lab/res/arges_base20m",
             "/workspace/chispa-lab/logs", "/workspace/chispa-lab/CODIGO.txt", "/workspace/runs/arges40m/config.json",
             "/workspace/runs/arges40m/log.jsonl", "/workspace/datos_arges/repos/stats.json", "/workspace/datos_arges/edu.json"]
    if a.pesados:
        rutas += ["/workspace/runs/arges40m/estable.pt", "/workspace/runs/arges40m/fotos"]
    for r in rutas:
        x = subprocess.run(["scp", *ssh_base(dst), "-P", str(dst[1]), "-r", f"{dst[0]}:{r}", str(local)], capture_output=True)
        print(("ok    " if x.returncode == 0 else "falta ") + r)
    subprocess.run(["scp", *ssh_base(dst), "-P", str(dst[1]), f"{dst[0]}:/workspace/datos_arges/tok/*.json", str(local)], capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("guardar-clave").set_defaults(f=guardar_clave)
    c = sub.add_parser("catalogo"); c.add_argument("--cloud", default="SECURE"); c.add_argument("--filtro", default="H100")
    c.set_defaults(f=catalogo)
    c = sub.add_parser("crear"); c.add_argument("--gpu", required=True); c.add_argument("--cloud", default="SECURE")
    c.add_argument("--nombre", default="arges-40m"); c.add_argument("--imagen", default=IMAGEN)
    c.add_argument("--disco", type=int, default=50); c.add_argument("--volumen", type=int, default=150)
    c.add_argument("--vcpu", type=int, default=16); c.add_argument("--ram", type=int, default=120)
    c.add_argument("--si", action="store_true"); c.add_argument("--otro", action="store_true"); c.set_defaults(f=crear)
    c = sub.add_parser("estado"); c.add_argument("--esperar", action="store_true"); c.set_defaults(f=estado)
    sub.add_parser("subir").set_defaults(f=subir)
    c = sub.add_parser("lanzar"); c.add_argument("etapa", choices=["datos", "entrenar"]); c.add_argument("--umbral")
    c.set_defaults(f=lanzar)
    c = sub.add_parser("traer"); c.add_argument("--pesados", action="store_true", help="también estable.pt y fotos/ (~4 GB)")
    c.set_defaults(f=traer)
    for n in ("parar", "arrancar", "borrar"):
        c = sub.add_parser(n); c.add_argument("--si", action="store_true"); c.set_defaults(f=lambda a, n=n: accion(a, n))
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
