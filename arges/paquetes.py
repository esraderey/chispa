"""Repo-Packs topológicos: 2 a 5 archivos del mismo repositorio ordenados por su grafo de imports locales (dependencias
antes que dependientes). En la mitad de los paquetes las dependencias van resumidas tras <|sym_stub|>; en la mitad el
archivo objetivo (el último) lleva FIM. Formato (el mismo que arma la extensión del editor):

<|repo_name|>repo
<|file_sep|>ruta/dep.py
<|sym_stub|>firmas...
<|file_sep|>ruta/objetivo.py
contenido, o <|fim_prefix|>pre<|fim_suffix|>suf<|fim_middle|>mid
"""
from __future__ import annotations

import ast, random

from .fim import Archivo, documento, etiquetas
from .stub import stub_de_arbol


def modulos(rutas) -> dict:
    """Nombre punteado (y cada sufijo suyo) -> ruta; los sufijos ambiguos se descartan."""
    m, ambiguos = {}, set()
    for r in rutas:
        partes = r[:-3].split("/")
        if partes[-1] == "__init__":
            partes = partes[:-1]
        for i in range(len(partes)):
            k = ".".join(partes[i:])
            if k in m and m[k] != r:
                ambiguos.add(k)
            m.setdefault(k, r)
    for k in ambiguos:
        m.pop(k, None)
    return m


def deps_locales(ruta, tree, mods) -> set:
    out = set()

    def res(nombre):
        p = nombre.split(".")
        for i in range(len(p), 0, -1):
            r = mods.get(".".join(p[:i]))
            if r:
                return r
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for al in n.names:
                out.add(res(al.name))
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                base = ruta.split("/")[:-1]
                base = base[:len(base) - (n.level - 1)] if n.level > 1 else base
                mod = ".".join(base + (n.module.split(".") if n.module else []))
            else:
                mod = n.module or ""
            for al in n.names:
                out.add(mods.get(f"{mod}.{al.name}") or res(mod) if mod else None)
    out.discard(None); out.discard(ruta)
    return out


def orden_topologico(objetivo, elegidos, grafo):
    vistos, orden = set(), []

    def visita(r):
        if r in vistos:
            return
        vistos.add(r)
        for d in sorted(grafo.get(r, ())):
            if d in elegidos:
                visita(d)
        orden.append(r)
    for r in sorted(elegidos):
        visita(r)
    orden.remove(objetivo)
    return orden + [objetivo]


def paquetes(repo, rng: random.Random, max_chars=6000, max_por_repo=8, p_stub=0.5, p_fim=0.5, max_deps=4):
    """Devuelve [(segmentos, tipo)] para un repositorio {"repo", "files": [{"path", "content"}]}."""
    arch = {f["path"]: Archivo(f["content"]) for f in repo["files"] if f["path"].endswith(".py")}
    arch = {r: a for r, a in arch.items() if a.tree is not None}
    if len(arch) < 2:
        return []
    mods = modulos(arch)
    grafo = {r: deps_locales(r, a.tree, mods) & set(arch) for r, a in arch.items()}
    objetivos = [r for r in sorted(grafo) if grafo[r]]
    rng.shuffle(objetivos)
    out = []
    for obj in objetivos[:max_por_repo]:
        elegidos, cola = {obj}, sorted(grafo[obj])
        rng.shuffle(cola)
        while cola and len(elegidos) < max_deps + 1:  # BFS: dependencias directas primero, luego transitivas
            d = cola.pop(0)
            if d not in elegidos:
                elegidos.add(d); cola += sorted(grafo[d] - elegidos)
        resumir = rng.random() < p_stub
        segs = [("<|repo_name|>", None), (repo["repo"] + "\n", None)]
        usado = len(repo["repo"]) + 16
        presupuesto_obj = min(len(arch[obj].src), max_chars // 2)
        n_deps = 0
        for r in orden_topologico(obj, elegidos, grafo)[:-1]:
            a = arch[r]
            cuerpo = stub_de_arbol(a.tree) if resumir else a.src
            if not resumir and usado + len(cuerpo) + presupuesto_obj > max_chars:
                cuerpo, es_stub = stub_de_arbol(a.tree), True  # no cabe entero: va resumido
            else:
                es_stub = resumir
            if not cuerpo or usado + len(cuerpo) + presupuesto_obj > max_chars:
                continue
            cab = [("<|file_sep|>", None), (r + "\n", None)] + ([("<|sym_stub|>", None)] if es_stub else [])
            segs += cab + [(cuerpo, etiquetas(Archivo(cuerpo)))]
            usado += len(cuerpo) + len(r) + 30; n_deps += 1
        if not n_deps:
            continue
        a = arch[obj]
        resto = max_chars - usado - len(obj) - 30
        segs += [("<|file_sep|>", None), (obj + "\n", None)]
        if rng.random() < p_fim:
            cuerpo, tipo = documento(a.src, rng, p_psm=0.5, p_spm=0.5, max_chars=resto, a=a)
        else:
            cuerpo, tipo = documento(a.src, rng, p_psm=0.0, p_spm=0.0, a=a)
        if tipo == "plano" and len(a.src) > resto:  # recorta el objetivo plano en frontera de línea
            k = a.src.rfind("\n", 0, resto) + 1
            if k <= 0:
                continue
            cuerpo = [(a.src[:k], cuerpo[0][1][:k])]
        segs += cuerpo
        out.append((segs, f"pack{n_deps + 1}_{'stub' if resumir else 'full'}_{tipo}"))
    return out
