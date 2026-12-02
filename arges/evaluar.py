"""Arges-Eval sobre los repositorios retenidos (Repo-Hash Holdout), con el modelo ya exportado a Hugging Face.

  bpb       bits por byte UTF-8 de archivos retenidos (ventanas de ctx sin solape, precedidas de <|endoftext|>)
  cursores  cursores al inicio de una sentencia (de ≤ 300 caracteres) dentro de un cuerpo de función; FIM PSM con el resto del archivo como
            sufijo y generación voraz hasta un token especial o --max-new. Mide coincidencia exacta (completa y primera
            línea), tasa de compilación de ast.parse(archivo original con lo generado insertado) — global y solo en
            completados multilínea — y tasa de alucinación de ámbito (entre los que compilan): completados con algún
            nombre cargado que no está ligado en el archivo, en lo generado, en los imports ni en builtins, o con un
            self.x que no existe en una clase sin bases. Suelo medido con un oráculo (lo generado = la verdad):
            2.5 % de falsos positivos por nombres que vienen de import * o ya estaban sin definir.
  repofim   llamadas a símbolos importados de otro archivo del repositorio: FIM con cabeceras <|sym_stub|> de los
            módulos locales importados y sin ellas; coincidencia exacta del resto de línea y del símbolo.
  evalplus  genera muestras para HumanEval+ y MBPP+ (requiere evalplus). Ejecutarlas es correr código generado: va en un
            sandbox aparte con  evalplus.evaluate --dataset humaneval --samples OUT/humaneval.jsonl
Sirve también para CHISPA-20M (tokens FIM <fim_*>, sin Repo-FIM con stubs), para comparar sobre los mismos retenidos.
Uso: python -m arges.evaluar --hf hf/chispa-arges-40m-python --datos DATOS_ARGES --out res/arges [--n 20000]
     [--que bpb,cursores,repofim,evalplus]
"""
from __future__ import annotations

import argparse, ast, hashlib, json, math, random, re, time
from pathlib import Path

import torch

from .corpus import repos
from .fim import Archivo, docstrings, ligados, parse, recortar
from .paquetes import deps_locales, modulos, orden_topologico
from .stub import stub_de_arbol

PARADAS = ["<|endoftext|>", "<|fim_pad|>", "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|file_sep|>", "<|repo_name|>",
           "<fim_prefix>", "<fim_suffix>", "<fim_middle>", "<pad>"]  # las cuatro últimas: nombres de CHISPA-20M


def fichas(tk):
    """Tokens FIM del modelo: los de Arges o, si no están, los de CHISPA-20M (que no tiene tokens de repositorio)."""
    if "<|fim_prefix|>" in tk.get_vocab():
        return {"pre": "<|fim_prefix|>", "suf": "<|fim_suffix|>", "mid": "<|fim_middle|>", "repo": True}
    return {"pre": "<fim_prefix>", "suf": "<fim_suffix>", "mid": "<fim_middle>", "repo": False}


def huella(hf_dir) -> str:
    """sha256 de los pesos del directorio HF: --reanudar no mezcla resultados de dos exportaciones distintas."""
    h = hashlib.sha256()
    for f in sorted(Path(hf_dir).glob("*.safetensors")) + sorted(Path(hf_dir).glob("*.bin")):
        with open(f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
    return h.hexdigest()[:16]


def cargar(hf_dir, dev):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tk = AutoTokenizer.from_pretrained(hf_dir); tk.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    return m, tk


def generar(m, tk, prompts, max_new, lote, presupuesto=1 << 28):
    """Voraz, por lotes ordenados por longitud en tokens; corta en el primer token de parada.

    Con relleno a la izquierda SDPA recibe una máscara y cae al kernel matemático, que materializa las puntuaciones del
    prellenado: lote × cabezas × L² floats (con L = 4,096 y lote 64 pidió 38 GiB en la H100). El lote se achica para que
    lote × L² no pase de `presupuesto` (2^28: ~8.6 GB con 8 cabezas en fp32)."""
    v = tk.get_vocab()
    stop = [v[s] for s in PARADAS if s in v]
    largos = [len(x) for x in tk(prompts, add_special_tokens=False).input_ids]
    orden = sorted(range(len(prompts)), key=lambda k: largos[k])
    out = [None] * len(prompts)
    s = 0
    while s < len(orden):
        n = 1  # orden creciente: el último del lote es el más largo y fija el relleno
        while n < lote and s + n < len(orden) and (n + 1) * (largos[orden[s + n]] + max_new) ** 2 <= presupuesto:
            n += 1
        idx = orden[s:s + n]; s += n
        enc = tk([prompts[k] for k in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=stop, pad_token_id=tk.pad_token_id)
        for k, fila in zip(idx, g[:, enc.input_ids.shape[1]:].tolist()):
            corte = next((i for i, t in enumerate(fila) if t in stop), len(fila))
            out[k] = tk.decode(fila[:corte])
    return out


def ajustar(tk, hacer, max_tok, chars=12000):
    """Llama a hacer(chars) -> prompt y reduce el presupuesto de caracteres hasta que el prompt quepa en max_tok."""
    while True:
        p = hacer(chars)
        if len(tk(p, add_special_tokens=False).input_ids) <= max_tok or chars < 200:
            return p
        chars = int(chars * 0.8)


def reservorio(it, n, rng):
    r = []
    for k, x in enumerate(it):
        if k < n:
            r.append(x)
        else:
            j = rng.randint(0, k)
            if j < n:
                r[j] = x
    return r


# ---------------------------------------------------------------- BPB
def bpb(m, tk, datos, max_archivos, ctx):
    eot = tk.convert_tokens_to_ids("<|endoftext|>")
    nats, nbytes, k = 0.0, 0, 0
    for r in repos(datos, "heldout"):
        for f in r["files"]:
            seq = [eot] + tk(f["content"], add_special_tokens=False).input_ids
            for i in range(0, len(seq) - 1, ctx):
                x = torch.tensor([seq[i:i + ctx + 1]], device=m.device)
                with torch.no_grad():
                    lg = m(x[:, :-1]).logits.float()
                nats += float(torch.nn.functional.cross_entropy(lg[0], x[0, 1:], reduction="sum"))
            nbytes += len(f["content"].encode("utf-8")); k += 1
            if k >= max_archivos:
                return {"bpb": nats / math.log(2) / nbytes, "archivos": k, "bytes": nbytes}
    return {"bpb": nats / math.log(2) / max(1, nbytes), "archivos": k, "bytes": nbytes}


# ---------------------------------------------------------------- cursores en cuerpos de función
def _cursores(datos, n, seed, max_mid=300):
    rng = random.Random(seed)

    def it():
        for r in repos(datos, "heldout"):
            for f in r["files"]:
                a = Archivo(f["content"])
                if a.tree is None:
                    continue
                docs = {id(d) for d in docstrings(a.tree)}
                for fn in ast.walk(a.tree):
                    if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for s in fn.body:
                            if id(s) not in docs and s.lineno > fn.lineno:
                                i, j = a.pos(s.lineno, s.col_offset), a.fin_linea(s.end_lineno)
                                if j - i <= max_mid:  # que la verdad quepa en --max-new tokens
                                    yield (r["repo"], f["path"], a.src, i, j)
    return reservorio(it(), n, rng)


def _clase_de(tree, i, a):
    """ClassDef sin bases que contiene la posición i (para comprobar self.x), o None."""
    mejor = None
    for c in ast.walk(tree):
        if isinstance(c, ast.ClassDef):
            s, e = a.tramo(c)
            if s <= i < e and not c.bases and not c.keywords:
                mejor = c
    return mejor


def fuera_de_ambito(src_ins, i, j):
    """¿El código insertado en [i, j) carga algún nombre no ligado, o un self.x inexistente? Requiere que parsee."""
    a = Archivo(src_ins)
    lig = ligados(a.tree)
    clase = _clase_de(a.tree, i, a)
    attrs = None
    if clase is not None:
        attrs = {n.name for n in clase.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        for n in ast.walk(clase):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                attrs.add(n.id)
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id == "self":
                attrs.add(n.attr)
    for n in ast.walk(a.tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            s = a.pos(n.lineno, n.col_offset)
            if i <= s < j and n.id not in lig:
                return True
        elif attrs is not None and isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load) and \
                isinstance(n.value, ast.Name) and n.value.id == "self":
            s = a.pos(n.lineno, n.col_offset)
            if i <= s < j and n.attr not in attrs:
                return True
    return False


def cursores(m, tk, datos, n, seed, max_new, lote, ctx):
    cs = _cursores(datos, n, seed)
    F = fichas(tk)

    def prompt(src, i, j):
        def hacer(chars):
            a0, b1 = recortar(src, i, j, chars)
            return f"{F['pre']}{src[a0:i]}{F['suf']}{src[j:b1]}{F['mid']}"
        return ajustar(tk, hacer, ctx - max_new)
    gens = generar(m, tk, [prompt(s, i, j) for _, _, s, i, j in cs], max_new, lote)
    st = {"n": len(cs), "em": 0, "em_primera_linea": 0, "compila": 0, "multilinea": 0, "multilinea_compila": 0,
          "fuera_de_ambito": 0}
    for (_, _, src, i, j), g in zip(cs, gens):
        verdad = src[i:j]
        st["em"] += g.rstrip() == verdad.rstrip()
        st["em_primera_linea"] += (g.split("\n")[0].strip() == verdad.split("\n")[0].strip())
        ins = g.rstrip("\n") + "\n"
        multi = ins.count("\n") > 1
        st["multilinea"] += multi
        nuevo = src[:i] + ins + src[j:]
        if parse(nuevo) is not None:
            st["compila"] += 1; st["multilinea_compila"] += multi
            st["fuera_de_ambito"] += fuera_de_ambito(nuevo, i, i + len(ins))
    n_ = max(1, st["n"])
    return {**st, "tasa_em": st["em"] / n_, "tasa_em_primera_linea": st["em_primera_linea"] / n_,
            "tasa_compilacion": st["compila"] / n_,
            "tasa_compilacion_multilinea": st["multilinea_compila"] / max(1, st["multilinea"]),
            "tasa_fuera_de_ambito": st["fuera_de_ambito"] / max(1, st["compila"])}


# ---------------------------------------------------------------- Repo-FIM con <|sym_stub|>
def _sitios_repo(datos, n, seed):
    rng = random.Random(seed)

    def it():
        for r in repos(datos, "heldout"):
            arch = {f["path"]: Archivo(f["content"]) for f in r["files"] if f["path"].endswith(".py")}
            arch = {p: a for p, a in arch.items() if a.tree is not None}
            if len(arch) < 2:
                continue
            mods = modulos(arch)
            grafo = {p: deps_locales(p, a.tree, mods) & set(arch) for p, a in arch.items()}
            for p, a in arch.items():
                if not grafo[p]:
                    continue
                nombres, alias_mod = set(), set()
                for nd in ast.walk(a.tree):
                    if isinstance(nd, ast.ImportFrom) and deps_locales(p, ast.Module(body=[nd], type_ignores=[]), mods) & grafo[p]:
                        nombres |= {al.asname or al.name for al in nd.names}
                    elif isinstance(nd, ast.Import) and deps_locales(p, ast.Module(body=[nd], type_ignores=[]), mods) & grafo[p]:
                        alias_mod |= {al.asname or al.name.split(".")[0] for al in nd.names}
                for nd in ast.walk(a.tree):
                    if not isinstance(nd, ast.Call):
                        continue
                    fn = nd.func
                    if isinstance(fn, ast.Name) and fn.id in nombres:
                        i, sim = a.pos(fn.lineno, fn.col_offset), fn.id
                    elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in alias_mod:
                        e = a.pos(fn.end_lineno, fn.end_col_offset); i, sim = e - len(fn.attr), fn.attr
                    else:
                        continue
                    j = a.src.find("\n", i); j = len(a.src) if j < 0 else j
                    yield (r["repo"], p, i, j, sim, {d: arch[d] for d in grafo[p]}, a, grafo)
    return reservorio(it(), n, rng)


def repofim(m, tk, datos, n, seed, max_new, lote, ctx):
    sitios = _sitios_repo(datos, n, seed)
    F = fichas(tk)
    res = {}
    for con_stub in ((True, False) if F["repo"] else (False,)):
        prompts = []
        for repo, p, i, j, sim, deps, a, grafo in sitios:
            cab = ""
            if con_stub:
                cab = f"<|repo_name|>{repo}\n"
                for d in orden_topologico(p, set(deps) | {p}, grafo)[:-1]:
                    s = stub_de_arbol(deps[d].tree)
                    if s:
                        cab += f"<|file_sep|>{d}\n<|sym_stub|>{s}"
                cab += f"<|file_sep|>{p}\n"

            def hacer(chars, a=a, i=i, j=j, cab=cab):
                a0, b1 = recortar(a.src, i, j, max(200, chars - len(cab)))
                return f"{cab}{F['pre']}{a.src[a0:i]}{F['suf']}{a.src[j:b1]}{F['mid']}"
            prompts.append(ajustar(tk, hacer, ctx - max_new))
        gens = generar(m, tk, prompts, max_new, lote)
        em = sum(g.split("\n")[0].strip() == s[6].src[s[2]:s[3]].strip() for g, s in zip(gens, sitios))
        es = sum(re.match(r"\s*" + re.escape(s[4]) + r"\b", g) is not None for g, s in zip(gens, sitios))
        k = "con_stub" if con_stub else "sin_contexto"
        res[k] = {"n": len(sitios), "em_resto_linea": em / max(1, len(sitios)), "em_simbolo": es / max(1, len(sitios))}
    return res


# ---------------------------------------------------------------- HumanEval+ / MBPP+
def evalplus_muestras(m, tk, out, max_new, lote):
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    corte = re.compile(r"\n(?:def |class |if __name__|print\(|assert |#)")
    res = {}
    for nombre, ds in (("humaneval", get_human_eval_plus()), ("mbpp", get_mbpp_plus())):
        ids = sorted(ds)
        gens = generar(m, tk, [ds[k]["prompt"] for k in ids], max_new, lote)
        with open(out / f"{nombre}.jsonl", "w", encoding="utf-8") as f:
            for k, g in zip(ids, gens):
                mm = corte.search(g)
                f.write(json.dumps({"task_id": k, "solution": ds[k]["prompt"] + (g[:mm.start()] if mm else g)}) + "\n")
        res[nombre] = {"muestras": str(out / f"{nombre}.jsonl"), "n": len(ids)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True); ap.add_argument("--datos", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20000); ap.add_argument("--n-repo", type=int, default=5000)
    ap.add_argument("--bpb-archivos", type=int, default=2000); ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max-new", type=int, default=128); ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--que", default="bpb,cursores,repofim")
    ap.add_argument("--reanudar", action="store_true",
                    help="conservar las partes ya medidas en OUT/arges_eval.json si son del mismo modelo y la misma semilla")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m, tk = cargar(a.hf, dev)
    ctx = m.config.max_position_embeddings
    datos = Path(a.datos)
    res = {"hf": a.hf, "seed": a.seed, "dispositivo": dev, "huella": huella(a.hf)}
    previo = {}
    if a.reanudar and (out / "arges_eval.json").exists():
        previo = json.load(open(out / "arges_eval.json"))
        # sin "huella": resultados de antes de que existiera (mismo directorio y semilla)
        if (previo.get("hf"), previo.get("seed")) != (a.hf, a.seed) or previo.get("huella", res["huella"]) != res["huella"]:
            previo = {}
    for q in a.que.split(","):
        if q in previo:
            res[q] = previo[q]; res.setdefault("segundos", {})[q] = previo.get("segundos", {}).get(q)
            print(q, "(ya medido)", json.dumps(res[q]), flush=True)
            continue
        t = time.time()
        if q == "bpb":
            res[q] = bpb(m, tk, datos, a.bpb_archivos, ctx)
        elif q == "cursores":
            res[q] = cursores(m, tk, datos, a.n, a.seed, a.max_new, a.lote, ctx)
        elif q == "repofim":
            res[q] = repofim(m, tk, datos, a.n_repo, a.seed, a.max_new, a.lote, ctx)
        elif q == "evalplus":
            res[q] = evalplus_muestras(m, tk, out, 384, a.lote)
        res.setdefault("segundos", {})[q] = round(time.time() - t, 1)
        json.dump(res, open(out / "arges_eval.json", "w"), indent=1)
        print(q, json.dumps(res[q]), flush=True)


if __name__ == "__main__":
    main()
