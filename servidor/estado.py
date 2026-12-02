"""Estado de la corrida de Arges en el pod, en una línea JSON. Lo ejecuta servidor/vigia.py por SSH (python3 - < estado.py),
así que no hace falta que esté en el pod. Solo lee: no toca la corrida."""
import glob, json, os, re, shutil, subprocess, time

B = os.environ.get("ARGES_BASE", "/workspace")
L = f"{B}/chispa-lab/logs"
TRAIN = f"{B}/runs/arges40m/log.jsonl"
ERR = re.compile(r"Traceback|Error|Killed|out of memory|No space left", re.I)


def cola(p, n=12):
    try:
        with open(p, errors="replace") as f:
            return [l[:300] for l in f.read().splitlines()[-n:]]
    except OSError:
        return []


def run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None


r = {"t": int(time.time())}
r["hechos"] = sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{L}/*.done"))
r["etapa"] = "entrenar" if os.path.exists(f"{L}/arges_entrenar.out") else ("datos" if os.path.exists(f"{L}/arges_datos.out") else None)
r["paso"] = None
if r["etapa"]:
    for l in reversed(cola(f"{L}/arges_{r['etapa']}.out", 400)):
        m = re.search(r"empieza (\S+)", l)
        if m:
            r["paso"] = m.group(1); break
    r["cola_out"] = cola(f"{L}/arges_{r['etapa']}.out", 6)
ps = run("pgrep", "-af", r"servidor/arges_(datos|entrenar)\.sh")
r["script_vivo"] = None if ps is None else bool(ps.strip())
py = run("pgrep", "-af", r"python.* -m (arges|chispa)\.")
r["modulos"] = None if py is None else sorted(set(re.findall(r"-m ((?:arges|chispa)\.\w+)", py)))
if r["paso"]:
    c = cola(f"{L}/{r['paso']}.log", 12)
    r["cola_paso"] = c[-4:]
    r["error_en_paso"] = any(ERR.search(l) for l in c)
if os.path.exists(TRAIN):
    lineas = cola(TRAIN, 3)
    r["train_registros"] = sum(1 for _ in open(TRAIN))
    r["train_ultimo"] = json.loads(lineas[-1]) if lineas else None
    r["train_edad_s"] = int(time.time() - os.path.getmtime(TRAIN))
du = run("du", "-sb", B)  # en RunPod /workspace es MooseFS: df muestra el clúster entero, no la cuota del volumen
if du and du.split()[0].isdigit():
    r["workspace_gb"] = round(int(du.split()[0]) / 1e9, 1)
try:
    d = shutil.disk_usage(B)
    r["disco_pct"] = round(100 * d.used / d.total, 1); r["disco_libre_gb"] = round(d.free / 1e9, 1)
except OSError:
    pass
g = run("nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw", "--format=csv,noheader,nounits")
if g:
    r["gpu"] = dict(zip(("util", "mem_mb", "temp", "w"), (x.strip() for x in g.split(","))))
for f, k in (("/sys/fs/cgroup/memory.current", "ram_gb"), ("/sys/fs/cgroup/memory.max", "ram_max_gb")):
    try:
        v = open(f).read().strip()
        r[k] = round(int(v) / 1e9, 1) if v.isdigit() else v
    except OSError:
        pass
print(json.dumps(r))
