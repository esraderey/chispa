"""FIM consciente del AST y clases léxicas por carácter (para la pérdida ponderada del decaimiento).

Un documento es una lista de segmentos (texto, clases) — clases es un bytearray del mismo largo que el texto, o None
para los tokens especiales — que `codificar` convierte en ids y en la clase de cada token.

FIM: con prob. 0.25 PSM y 0.25 SPM; dentro, el 85 % de los cortes cae en un nodo del AST (llamada, lado derecho de una
asignación, return, o el cuerpo de un if/for/while/with, eligiendo primero el tipo y luego el nodo) y el 15 % en un tramo
arbitrario de una línea. PSM: <|fim_prefix|>pre<|fim_suffix|>suf<|fim_middle|>mid
SPM (variante de bigcode, prefijo y medio contiguos): <|fim_prefix|><|fim_suffix|>suf<|fim_middle|>pre mid
"""
from __future__ import annotations

import ast, builtins, hashlib, io, random, tokenize, warnings

NORMAL, LEXICA, COMENTARIO = 0, 1, 2
PESOS = (1.0, 1.35, 0.25)
BUILTINS = set(dir(builtins)) | {"self", "cls", "__name__", "__file__", "__doc__"}
_DEF = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def parse(src: str):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


class Archivo:
    """Fuente con su AST y conversión de (línea, columna en bytes UTF-8 del AST) a índice de carácter."""

    def __init__(self, src: str, tree=None):
        self.src = src
        self.tree = tree if tree is not None else parse(src)
        self.lineas = src.split("\n")
        self.ini, k = [], 0
        for l in self.lineas:
            self.ini.append(k); k += len(l) + 1

    def pos(self, lineno, col):
        l = self.lineas[lineno - 1]
        return self.ini[lineno - 1] + (col if l.isascii() else len(l.encode()[:col].decode("utf-8", "ignore")))

    def tramo(self, n):
        return self.pos(n.lineno, n.col_offset), self.pos(n.end_lineno, n.end_col_offset)

    def fin_linea(self, lineno):  # índice tras el "\n" de la línea lineno
        return min(len(self.src), self.ini[lineno - 1] + len(self.lineas[lineno - 1]) + 1)


def docstrings(tree):
    for n in [tree] + [m for m in ast.walk(tree) if isinstance(m, _DEF)]:
        b = getattr(n, "body", None)
        if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
            yield b[0]


def ligados(tree) -> set:
    """Nombres ligados en algún punto del archivo (aproximación de «en alcance» a nivel de archivo) más los builtins."""
    s = set(BUILTINS)
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            s.add(n.id)
        elif isinstance(n, _DEF):
            s.add(n.name)
        elif isinstance(n, ast.arg):
            s.add(n.arg)
        elif isinstance(n, ast.alias):
            s.add(n.asname or n.name.split(".")[0])
        elif isinstance(n, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and n.name:
            s.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            s.update(n.names)
    return s


def tokens_comentario(src):
    """(inicio, fin) en caracteres de los comentarios, vía tokenize; [] si tokenize falla."""
    out, ini, k = [], [], 0
    for l in src.split("\n"):
        ini.append(k); k += len(l) + 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for t in tokenize.generate_tokens(io.StringIO(src).readline):
                if t.type == tokenize.COMMENT:
                    out.append((ini[t.start[0] - 1] + t.start[1], ini[t.end[0] - 1] + t.end[1]))
    except (tokenize.TokenError, IndentationError, SyntaxError, IndexError, RecursionError):
        return []
    return out


def etiquetas(a: Archivo) -> bytearray:
    """Clase por carácter: 1 = identificador ligado en carga, atributo (.metodo) o nombre de argumento con nombre;
    2 = comentario o docstring; 0 = resto."""
    cls = bytearray(len(a.src))
    if a.tree is None:
        return cls

    def marca(i, j, v):
        if j > i:
            cls[i:j] = bytes([v]) * (j - i)
    lig = ligados(a.tree)
    for n in ast.walk(a.tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in lig:
            marca(*a.tramo(n), LEXICA)
        elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
            e = a.pos(n.end_lineno, n.end_col_offset); marca(e - len(n.attr), e, LEXICA)
        elif isinstance(n, ast.keyword) and n.arg and hasattr(n, "lineno"):
            s = a.pos(n.lineno, n.col_offset); marca(s, s + len(n.arg), LEXICA)
    for d in docstrings(a.tree):
        marca(*a.tramo(d), COMENTARIO)
    for i, j in tokens_comentario(a.src):
        marca(i, j, COMENTARIO)
    return cls


def hash_ast(tree) -> str:
    """Huella del AST sin docstrings ni posiciones (descontaminación por estructura)."""
    for d in list(docstrings(tree)):
        d.value = ast.Constant("")
    return hashlib.sha1(ast.dump(tree, annotate_fields=False, include_attributes=False).encode()).hexdigest()[:20]


# ---------------------------------------------------------------- cortes FIM
def candidatos(a: Archivo, max_mid: int) -> dict:
    c = {"llamada": [], "asignacion": [], "retorno": [], "bloque": []}
    if a.tree is None:
        return c

    def add(k, ij):
        if 0 < ij[1] - ij[0] <= max_mid:
            c[k].append(ij)
    for n in ast.walk(a.tree):
        if isinstance(n, ast.Call):
            add("llamada", a.tramo(n))
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and n.value is not None:
            add("asignacion", a.tramo(n.value))
        elif isinstance(n, ast.Return):
            add("retorno", a.tramo(n))
        if isinstance(n, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)) and n.body \
                and n.body[0].lineno > n.lineno:
            add("bloque", (a.ini[n.body[0].lineno - 1], a.fin_linea(n.body[-1].end_lineno)))
    return c


def corte_linea(a: Archivo, rng: random.Random):
    """Tramo arbitrario dentro de una línea con contenido (el usuario escribe a mitad de una expresión)."""
    con = [i for i, l in enumerate(a.lineas) if l.strip()]
    if not con:
        return None
    i = rng.choice(con); l = a.lineas[i]
    ind = len(l) - len(l.lstrip())
    s, e = a.ini[i] + ind, a.ini[i] + len(l)
    if e - s < 2:
        return None
    x = rng.randint(s, e - 1)
    return x, (e if rng.random() < 0.5 else rng.randint(x + 1, e))


def elegir_corte(a: Archivo, rng: random.Random, p_ast=0.85, max_mid=1500):
    if rng.random() < p_ast:
        c = candidatos(a, max_mid)
        tipos = [k for k in c if c[k]]
        if tipos:
            k = rng.choice(tipos)
            return rng.choice(c[k]), "ast_" + k
    r = corte_linea(a, rng)
    return (r, "linea") if r else (None, None)


def recortar(src, i, j, max_chars):
    """Recorta prefijo y sufijo en frontera de línea para que el documento quepa; devuelve (a0, b1)."""
    a0, b1 = 0, len(src)
    resto = max(0, max_chars - (j - i))
    if i + (len(src) - j) > resto:
        cp = min(i, max(resto * 3 // 4, resto - (len(src) - j)))
        cs = min(len(src) - j, resto - cp)
        a0 = i - cp
        if a0 > 0:
            k = src.find("\n", a0, i); a0 = k + 1 if k >= 0 else i
        b1 = j + cs
        if b1 < len(src):
            k = src.rfind("\n", j, b1); b1 = k + 1 if k >= 0 else j
    return a0, b1


def segmentos_fim(src, cls, i, j, modo, max_chars):
    a0, b1 = recortar(src, i, j, max_chars)
    pre, suf, mid = (src[a0:i], cls[a0:i]), (src[j:b1], cls[j:b1]), (src[i:j], cls[i:j])
    if modo == "psm":
        return [("<|fim_prefix|>", None), pre, ("<|fim_suffix|>", None), suf, ("<|fim_middle|>", None), mid]
    return [("<|fim_prefix|>", None), ("<|fim_suffix|>", None), suf, ("<|fim_middle|>", None), pre, mid]


def documento(src, rng: random.Random, p_psm=0.25, p_spm=0.25, p_ast=0.85, max_chars=5500, max_mid=1500, a=None):
    """Documento de entrenamiento de un archivo: (segmentos, tipo). max_chars acota los FIM para que quepan en la ventana."""
    a = a or Archivo(src)
    cls = etiquetas(a)
    u = rng.random()
    if u < p_psm + p_spm:
        modo = "psm" if u < p_psm else "spm"
        ij, tipo = elegir_corte(a, rng, p_ast, max_mid)
        if ij:
            return segmentos_fim(src, cls, ij[0], ij[1], modo, max_chars), f"{modo}_{tipo}"
    return [(src, cls)], "plano"


def codificar(tk, segs, eot_id=0):
    """Segmentos -> (ids, clases por token) con <|endoftext|> al final. La clase de un token es la de su último carácter.

    Los tokens de control solo salen de los segmentos especiales: el texto (que puede contener "<|endoftext|>" literal)
    se codifica con encode_special_tokens=True. Los tramos de texto contiguos se codifican juntos (prefijo y medio en SPM).
    """
    import numpy as np
    from .tok import ESPECIALES
    ids, cls, tramo = [], [], []

    def vaciar():
        if not tramo:
            return
        texto = "".join(t for t, _ in tramo)
        c = np.frombuffer(bytes(bytearray().join(c for _, c in tramo)), dtype=np.uint8)
        e = tk.encode(texto, add_special_tokens=False)
        ini = np.fromiter((a for a, _ in e.offsets), dtype=np.int64, count=len(e.ids))
        fin = np.fromiter((b for _, b in e.offsets), dtype=np.int64, count=len(e.ids))
        ids.extend(e.ids)
        cls.append(np.where(fin > ini, c[np.clip(fin - 1, 0, max(0, len(c) - 1))] if len(c) else 0, 0).astype(np.uint8))
        tramo.clear()

    previo = tk.encode_special_tokens
    tk.encode_special_tokens = True
    try:
        for t, c in segs:
            if c is None and t in ESPECIALES:
                vaciar(); ids.append(tk.token_to_id(t)); cls.append(np.zeros(1, np.uint8))
            elif t:
                tramo.append((t, c if c is not None else bytes(len(t))))
        vaciar()
    finally:
        tk.encode_special_tokens = previo
    return ids + [eot_id], np.concatenate(cls + [np.zeros(1, np.uint8)])
