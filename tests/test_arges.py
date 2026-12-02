"""Pruebas de CHISPA-Arges-40M: arquitectura exacta, aislamiento por documento, exportación a Qwen3, Muon, tokenizador,
FIM por AST, clases léxicas, resúmenes de firmas, Repo-Packs y filtros del corpus.  python -m pytest tests -q"""
import ast, random, textwrap
from pathlib import Path

import pytest
import torch

from arges.modelo import Arges, Config, PARAMS_ARGES_40M, estructura, mascara, perdida

RAIZ = Path(__file__).resolve().parents[1]
FUENTES = sorted((RAIZ / "arges").glob("*.py")) + sorted((RAIZ / "chispa").glob("*.py"))
CHICO = dict(vocab=100, d=64, n_layer=2, n_head=4, n_kv=2, hd=16, ffn=96, ctx=64, eot=0)


def test_parametros_exactos():
    m = Arges(Config(mtp=False))
    assert m.n_params() == PARAMS_ARGES_40M == 39_733_120
    assert Arges(Config(mtp=True)).n_params() == PARAMS_ARGES_40M  # el MTP no cuenta en el exportable
    capa = sum(p.numel() for p in m.layers[0].parameters())
    assert capa == 1_672_064
    mats = [n for n, p in m.named_parameters() if p.ndim == 2 and "embed" not in n]
    assert len(mats) == 140
    assert m.n_params() * 2 == 79_466_240  # bytes en bf16
    c = m.c
    assert 2 * c.n_layer * c.n_kv * c.hd * 2 == 10_240  # caché KV por token en bf16


def test_documentos_aislados():
    torch.manual_seed(0)
    m = Arges(Config(**CHICO)).eval()
    a = torch.randint(1, 100, (1, 9)); b = torch.randint(1, 100, (1, 12))
    x = torch.cat([a, torch.zeros(1, 1, dtype=torch.long), b], 1)  # docA <|endoftext|> docB
    pos, doc = estructura(x, 0)
    assert pos[0, 10].item() == 0 and doc[0, 9].item() == 0 and doc[0, 10].item() == 1
    with torch.no_grad():
        h = m(x, pos, mascara(doc, "sdpa"))
        hb = m(b)
        ha = m(a)
    assert torch.allclose(h[:, 10:], hb, atol=1e-5)
    assert torch.allclose(h[:, :9], ha, atol=1e-5)


def test_exportacion_qwen3():
    pytest.importorskip("transformers")
    from arges.export_hf import a_hf, dif_logits
    torch.manual_seed(0)
    m = Arges(Config(**CHICO)).eval()
    hf = a_hf(m)
    assert dif_logits(m, hf, n=50) < 1e-4
    assert sum(p.numel() for p in hf.parameters()) == m.n_params()


def test_perdida():
    torch.manual_seed(0)
    m = Arges(Config(**CHICO))
    x = torch.randint(1, 100, (2, 16)); x[0, 5] = 0
    y = torch.randint(1, 100, (2, 16)); cls = torch.zeros(2, 16, dtype=torch.long)
    pos, doc = estructura(x, 0)
    h = m(x, pos, mascara(doc))
    l1, p1 = perdida(m, h, x, y, cls, torch.tensor([1.0, 1.35, 0.25]), 0.0)
    assert abs(p1["ce"] - p1["lw"]) < 1e-5  # todo clase 0: ponderada == plana
    l2, p2 = perdida(m, h, x, y, None, None, 0.15)
    assert "mtp" in p2 and abs(l2.item() - (p2["ce"] + 0.15 * p2["mtp"])) < 1e-4
    l2.backward()
    assert m.mtp.proj.weight.grad is not None


def test_muon_ortogonal_y_decaimiento_cauto():
    from arges.muon import Muon, newton_schulz5
    torch.manual_seed(0)
    s = torch.linalg.svdvals(newton_schulz5(torch.randn(128, 64)).float())
    assert s.min() > 0.5 and s.max() < 1.3
    p0 = torch.randn(32, 16); g = torch.randn(32, 16)
    res = []
    for wd in (0.0, 0.5):
        p = torch.nn.Parameter(p0.clone()); p.grad = g.clone()
        Muon([p], lr=0.1, wd=wd).step(); res.append(p.detach().clone())
    u = (p0 - res[0]) / 0.1
    esperado = res[0] - 0.1 * 0.5 * p0 * ((u * p0) > 0)
    assert torch.allclose(res[1], esperado, atol=1e-6)


@pytest.fixture(scope="module")
def tk():
    from arges.tok import entrenar_desde
    textos = [f.read_text(encoding="utf-8") for f in FUENTES] * 3
    return entrenar_desde(iter(textos), None, vocab=700)


def test_tokenizador(tk):
    from arges.tok import ESPECIALES, SANGRIAS
    for i, s in enumerate(ESPECIALES):
        assert tk.token_to_id(s) == i
        assert tk.encode(f"a{s}b").ids.count(i) == 1
    for k in SANGRIAS:
        assert ("\n" + " " * k) in tk.encode("x\n" + " " * k + "return y").tokens
    assert tk.encode("x = 2024").tokens[-4:] == ["2", "0", "2", "4"]
    from arges.fim import codificar
    for f in FUENTES:
        t = f.read_text(encoding="utf-8")
        ids, _ = codificar(tk, [(t, None)])
        assert tk.decode(ids[:-1], skip_special_tokens=False) == t
    ids, _ = codificar(tk, [("<|fim_prefix|>", None), ("x = '<|endoftext|>'\n    y", None)])
    assert ids.count(0) == 1 and ids[0] == 1 and tk.token_to_id("\n    ") in ids  # solo el EOT final es control


def test_fim_y_codificar(tk):
    from arges.fim import codificar, documento
    tipos = set()
    for f in FUENTES:
        src = f.read_text(encoding="utf-8")
        for seed in range(12):
            segs, tipo = documento(src, random.Random(seed), p_psm=0.5, p_spm=0.5)
            tipos.add(tipo.split("_")[0] + ("_ast" if "_ast" in tipo else ""))
            for t, c in segs:
                assert c is None or len(c) == len(t)
            textos = [t for t, c in segs if c is not None]
            if tipo.startswith("psm"):
                pre, suf, mid = textos
                assert pre + mid + suf in src
            elif tipo.startswith("spm"):
                suf, pre, mid = textos
                assert pre + mid + suf in src
            if "_ast_" in tipo:
                ast.parse(textwrap.dedent(mid) if tipo.endswith("bloque") else mid.strip())
            ids, cls = codificar(tk, segs)
            assert len(ids) == len(cls) and ids[-1] == 0
    assert {"psm_ast", "spm_ast", "psm", "spm"} <= tipos


def test_etiquetas():
    from arges.fim import Archivo, etiquetas, COMENTARIO, LEXICA, NORMAL
    src = 'import os\n# comentario\ndef f(a, b=1):\n    """doc"""\n    return os.path.join(a, sep=b)\n'
    c = etiquetas(Archivo(src))
    at = lambda s, k=0: c[src.index(s, k)]
    assert at("# comentario") == COMENTARIO and at('"""doc"""') == COMENTARIO
    r = src.index("return")
    assert at("os", r) == LEXICA and at("path", r) == LEXICA and at("join", r) == LEXICA
    assert at("sep", r) == LEXICA and at("a,", r) == LEXICA
    assert at("def") == NORMAL and c[r] == NORMAL


def test_stub():
    from arges.stub import stub
    src = textwrap.dedent('''
        import os
        """Módulo."""
        LIMITE: int = 10
        _privado = 3
        class A(Base):
            """Doc de A."""
            x: int = 0
            def __init__(self, y: str):
                self.y = y
                self._z = 1
            def m(self, k: int) -> str:
                return str(k)
            def _oculto(self): pass
        async def g(a, *, b: float = 1.0) -> None:
            await a
        def _h(): pass
    ''')
    s = stub(src)
    ast.parse(s)
    assert "class A(Base):" in s and "def m(self, k: int) -> str: ..." in s and "async def g(a, *, b: float=1.0) -> None: ..." in s
    assert "y = ..." in s and "x: int = ..." in s and "LIMITE: int = ..." in s
    assert "_privado" not in s and "_oculto" not in s and "_z" not in s and "_h" not in s
    assert "import" not in s and "Doc de A" not in s and "return" not in s


def test_paquetes_topologicos():
    from arges.paquetes import deps_locales, modulos, orden_topologico, paquetes
    from arges.fim import parse
    files = {"pkg/__init__.py": "", "pkg/a.py": "def f(x: int) -> int:\n    return x + 1\n",
             "pkg/b.py": "from .a import f\n\ndef g(y):\n    return f(y) * 2\n",
             "pkg/c.py": "from pkg.b import g\nimport pkg.a as a\n\ndef h(z):\n    return g(a.f(z))\n"}
    mods = modulos(files)
    grafo = {p: deps_locales(p, parse(s), mods) & set(files) for p, s in files.items()}
    assert grafo["pkg/b.py"] == {"pkg/a.py"} and grafo["pkg/c.py"] == {"pkg/a.py", "pkg/b.py"}
    assert orden_topologico("pkg/c.py", {"pkg/a.py", "pkg/b.py", "pkg/c.py"}, grafo) == ["pkg/a.py", "pkg/b.py", "pkg/c.py"]
    repo = {"repo": "u/r", "files": [{"path": p, "content": s} for p, s in files.items()]}
    vistos = 0
    for seed in range(10):
        for segs, tipo in paquetes(repo, random.Random(seed)):
            texto = "".join(t for t, _ in segs)
            assert texto.startswith("<|repo_name|>u/r\n<|file_sep|>")
            if "pkg/c.py\n" in texto:
                assert texto.index("pkg/a.py\n") < texto.index("pkg/b.py\n") < texto.index("pkg/c.py\n")
                vistos += 1
            assert ("<|sym_stub|>" in texto) == ("_stub_" in tipo)
    assert vistos


def test_filtros_corpus():
    from arges.corpus import filtrar
    bueno = "def f(x):\n    return x * 2\n"
    assert filtrar("a.py", bueno, "mit")[0] is None
    assert filtrar("a.py", bueno, "gpl-3.0")[0] == "licencia"
    assert filtrar("a.py", bueno, "unlicense")[0] == "licencia"
    assert filtrar("a.py", "print 'hola'\n", "mit")[0] == "no_parsea"
    assert filtrar("a.py", "# Generated by Django 3.2\n" + bueno, "mit")[0] == "autogenerado"
    assert filtrar("a.py", 'X = """' + "texto " * 200 + '"""\n' + bueno, "mit")[0] == "literales"
    assert filtrar("a.py", bueno.replace("\n", "\r\n"), "apache-2.0")[1] == bueno


def test_mezcla_sin_sinteticos():
    from arges.train import MEZCLA_DEC, MEZCLA_EST, efectiva
    hay = {"py": 1, "packs": 1, "packs4k": 1}
    assert efectiva(MEZCLA_EST, hay) == pytest.approx({"py": 0.75, "packs": 0.25})
    assert efectiva(MEZCLA_DEC, hay) == pytest.approx({"py": 0.60, "packs4k": 0.40})
    assert efectiva(MEZCLA_DEC, {"py": 1, "packs": 1}) == pytest.approx({"py": 0.60, "packs": 0.40})


def _hay_flex():
    import importlib.util
    return torch.cuda.is_available() and importlib.util.find_spec("triton") is not None


@pytest.mark.skipif(not _hay_flex(), reason="FlexAttention compilada necesita CUDA y Triton (se corre en el servidor)")
def test_flex_igual_a_sdpa_y_compilado():
    """Camino de entrenamiento del servidor: FlexAttention con máscara por documento y modelo compilado, frente a SDPA."""
    torch.manual_seed(0)
    c = Config(vocab=512, d=128, n_layer=2, n_head=4, n_kv=2, hd=64, ffn=256, ctx=512, eot=0)
    m = Arges(c).cuda()
    x = torch.randint(1, 512, (2, 512), device="cuda"); x[0, 100] = 0; x[0, 300] = 0; x[1, 37] = 0
    y = torch.randint(1, 512, (2, 512), device="cuda")
    pos, doc = estructura(x, 0)
    grads = []
    for modo, f in (("sdpa", m), ("flex", m), ("flex", torch.compile(m))):
        m.zero_grad()
        h = f(x, pos, mascara(doc, modo))
        loss, _ = perdida(m, h, x, y, None, None, 0.15)
        loss.backward()
        grads.append((h.detach(), m.layers[0].self_attn.q_proj.weight.grad.clone()))
    for h, g in grads[1:]:
        assert (h - grads[0][0]).abs().max() < 1e-3
        assert (g - grads[0][1]).abs().max() / grads[0][1].abs().max() < 1e-2


def test_entrenamiento_con_fotos(tmp_path, tk):
    """El trainer de punta a punta con un modelo diminuto: fases, fotos en safetensors, estable.pt con optimizadores."""
    import json
    import numpy as np
    from safetensors import safe_open
    from arges import train
    datos = tmp_path / "datos"; (datos / "tok").mkdir(parents=True)
    tk.save(str(datos / "tok" / "tokenizer.json"))
    g = np.random.default_rng(0)
    for nombre in ("py", "packs"):
        t = g.integers(8, 700, 20000).astype(np.uint16); t[149::150] = 0  # documentos de 150 tokens
        t.tofile(datos / "tok" / f"{nombre}-000.bin"); np.zeros(len(t), np.uint8).tofile(datos / "tok" / f"{nombre}-000.cls")
        np.concatenate([[0], np.flatnonzero(t == 0)[:-1] + 1]).astype(np.int64).tofile(datos / "tok" / f"{nombre}-000.idx")
    out = tmp_path / "run"
    train.entrenar(train.parser().parse_args([
        "--datos", str(datos), "--out", str(out), "--tokens", "2048", "--warm", "256", "--decay", "768",
        "--batch-tokens", "256", "--ctx-est", "32", "--ctx-dec", "64", "--micro-est", "4", "--micro-dec", "2",
        "--d", "64", "--layers", "2", "--heads", "4", "--kv", "2", "--hd", "16", "--ffn", "96",
        "--foto-cada", "3", "--ckpt-min", "0", "--log-every", "1"]))
    log = [json.loads(l) for l in open(out / "log.jsonl")]
    assert len(log) == 8 and log[-1]["fase"] == "dec" and log[-1]["ctx"] == 64 and log[0]["ctx"] == 32
    fotos = sorted((out / "fotos").glob("*.safetensors"))
    assert [f.name for f in fotos] == ["paso-000003.safetensors", "paso-000006.safetensors"]
    pesos = []
    for f in fotos:
        with safe_open(str(f), "pt") as s:
            assert int(s.metadata()["paso"]) == int(f.stem[-6:])
            pesos.append({k: s.get_tensor(k) for k in s.keys()})
    m = Arges(Config(**json.loads(open(out / "config.json").read())["config"]))
    assert set(pesos[0]) == set(m.state_dict()) and all(v.dtype == torch.float32 for v in pesos[0].values())
    assert not torch.equal(pesos[0]["layers.0.mlp.up_proj.weight"], pesos[1]["layers.0.mlp.up_proj.weight"])
    est = torch.load(out / "estable.pt", weights_only=False)
    assert est["step"] == 4 and len(est["opts"]) == 2 and (out / "final.pt").exists() and not (out / "ckpt.pt").exists()


def test_anidamiento_extremo():
    """Un AST que ast.parse acepta pero ast.dump no (falló en el pod con codeparrot-clean) se rechaza, no revienta."""
    from arges.corpus import filtrar
    from arges.stub import stub
    import ast, sys
    src = "x = " + " + ".join(["1"] * 1500) + "\n"  # 1,500 términos: parsea, pero ast.dump agota la recursión
    # Con el límite por defecto de Python (1000), como en la etapa de datos. torch.compile lo sube (la prueba de flex
    # corre antes en la GPU) y entonces ast.dump sí llega: se fija aquí para que la prueba no dependa del orden.
    limite = sys.getrecursionlimit()
    sys.setrecursionlimit(1000)
    try:
        ast.parse(src)
        assert filtrar("a.py", src, "mit")[0] == "anidado"
        s = stub("X = " + " + ".join(["1"] * 1500) + "\ndef f(a: int) -> int:\n    return a\n")
    finally:
        sys.setrecursionlimit(limite)
    assert s == "X = ...\ndef f(a: int) -> int: ...\n"


def test_generar_lotes_acotados(tk):
    """El lote de generación se achica con prompts largos (OOM en la H100 con L = 4,096 y lote 64) y el resultado no
    depende del tamaño del lote."""
    pytest.importorskip("transformers")
    from transformers import PreTrainedTokenizerFast
    from arges.evaluar import generar
    from arges.export_hf import a_hf
    torch.manual_seed(0)
    hf = a_hf(Arges(Config(**{**CHICO, "vocab": 768}))).eval()
    htk = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<|fim_pad|>", padding_side="left")
    base = (RAIZ / "arges" / "stub.py").read_text(encoding="utf-8")
    prompts = [base[k * 37: k * 37 + 8 + 9 * k] for k in range(12)]  # de ~2 a ~40 tokens
    lotes, gen0 = [], hf.generate

    def espia(**kw):
        lotes.append(tuple(kw["input_ids"].shape)); return gen0(**kw)
    hf.generate = espia
    a = generar(hf, htk, prompts, max_new=4, lote=8, presupuesto=3000)
    assert sum(b for b, _ in lotes) == len(prompts)
    assert all(b == 1 or b * (L + 4) ** 2 <= 3000 for b, L in lotes) and 1 < max(b for b, _ in lotes) < 8
    lotes.clear()
    assert generar(hf, htk, prompts, max_new=4, lote=1) == a
