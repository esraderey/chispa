"""Resumen de un módulo Python a sus firmas: el contenido que va tras <|sym_stub|>.

Conserva clases (con bases y decoradores), firmas tipadas de funciones y métodos públicos, atributos públicos de clase y
de instancia (self.x) y asignaciones públicas de módulo; quita cuerpos, docstrings, imports y nombres privados. Sin
dependencias: el mismo código sirve en el entrenamiento y en la extensión del editor, para que el formato sea idéntico.
"""
from __future__ import annotations

import ast
import warnings

_DEF = (ast.FunctionDef, ast.AsyncFunctionDef)


def _publico(n: str) -> bool:
    return not n.startswith("_") or (n.startswith("__") and n.endswith("__"))


def _elipsis():
    return ast.Expr(ast.Constant(...))


def _firma(f):
    return type(f)(name=f.name, args=f.args, body=[_elipsis()], decorator_list=f.decorator_list, returns=f.returns,
                   type_comment=None, type_params=getattr(f, "type_params", []), lineno=0, col_offset=0)


def _atributos_instancia(c: ast.ClassDef, ya: set) -> list:
    out = []
    for f in c.body:
        if not isinstance(f, _DEF):
            continue
        for n in ast.walk(f):
            t, ann = None, None
            if isinstance(n, ast.Assign):
                ts = n.targets
            elif isinstance(n, ast.AnnAssign):
                ts, ann = [n.target], n.annotation
            else:
                continue
            for t in ts:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self" \
                        and _publico(t.attr) and t.attr not in ya:
                    ya.add(t.attr)
                    out.append(ast.AnnAssign(target=ast.Name(t.attr), annotation=ann, value=None, simple=1) if ann
                               else ast.Assign(targets=[ast.Name(t.attr)], value=ast.Constant(...), lineno=0))
    return out


def _clase(c: ast.ClassDef):
    cuerpo, ya = [], set()
    for n in c.body:
        if isinstance(n, _DEF) and _publico(n.name):
            cuerpo.append(_firma(n)); ya.add(n.name)
        elif isinstance(n, ast.ClassDef) and _publico(n.name):
            cuerpo.append(_clase(n)); ya.add(n.name)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and _publico(n.target.id):
            cuerpo.append(ast.AnnAssign(target=n.target, annotation=n.annotation,
                                        value=ast.Constant(...) if n.value is not None else None, simple=1))
            ya.add(n.target.id)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and _publico(t.id) and t.id not in ya:
                    cuerpo.append(ast.Assign(targets=[ast.Name(t.id)], value=ast.Constant(...), lineno=0)); ya.add(t.id)
    cuerpo += _atributos_instancia(c, ya)
    return ast.ClassDef(name=c.name, bases=c.bases, keywords=c.keywords, body=cuerpo or [_elipsis()],
                        decorator_list=c.decorator_list, type_params=getattr(c, "type_params", []))


def stub_de_arbol(tree: ast.Module) -> str:
    cuerpo = []
    for n in tree.body:
        if isinstance(n, _DEF) and _publico(n.name):
            cuerpo.append(_firma(n))
        elif isinstance(n, ast.ClassDef) and _publico(n.name):
            cuerpo.append(_clase(n))
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and _publico(n.target.id):
            cuerpo.append(ast.AnnAssign(target=n.target, annotation=n.annotation,
                                        value=ast.Constant(...) if n.value is not None else None, simple=1))
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id == "__all__":
                    cuerpo.append(n)
                elif isinstance(t, ast.Name) and _publico(t.id):
                    cuerpo.append(ast.Assign(targets=[ast.Name(t.id)], value=ast.Constant(...), lineno=0))
    if not cuerpo:
        return ""
    try:
        txt = ast.unparse(ast.fix_missing_locations(ast.Module(body=cuerpo, type_ignores=[])))
    except RecursionError:
        return ""
    # "def f(x) -> int:\n    ..." -> "def f(x) -> int: ..."
    lineas = []
    for l in txt.split("\n"):
        if not l.strip():  # sin líneas en blanco: el resumen es para el modelo, no para leerlo
            continue
        if l.strip() == "..." and lineas and lineas[-1].rstrip().endswith(":"):
            lineas[-1] = lineas[-1].rstrip() + " ..."
        else:
            lineas.append(l)
    return "\n".join(lineas) + "\n"


def stub(src: str, max_chars: int = 4000) -> str | None:
    """Resumen de firmas de `src`, cortado en frontera de línea a max_chars; None si no parsea."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    s = stub_de_arbol(tree)
    if len(s) > max_chars:
        s = s[:s.rfind("\n", 0, max_chars) + 1]
    return s
