"""Tokenizador Arges-BPE-16k: BPE a nivel de byte, 16,384 piezas en total.

- Pretokenización: la expresión regular de Qwen2 tal cual (dígitos sueltos \\p{N}), para que llama.cpp la sirva con su
  pretokenizador «qwen2» sin código nuevo. Divide los dígitos de los literales y también los de los identificadores.
- Saltos con sangría: "\\n" + 2, 4, 8, 12, 16, 20 o 24 espacios son piezas propias (tokens añadidos, no especiales): se
  separan antes de la pretokenización, así que nunca se parten en "\\n" + espacios.
- Ocho tokens especiales (ids 0-7): <|endoftext|> y los de FIM, repositorio, separador de archivo y resumen de firmas.

Uso: python -m arges.tok entrenar --datos DATOS_ARGES [--chars 2e8]
     python -m arges.tok comparar --datos DATOS_ARGES --otro RUTA/tokenizer.json [--archivos 2000]
"""
from __future__ import annotations

import argparse, json, re
from pathlib import Path

ESPECIALES = ["<|endoftext|>", "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>",
              "<|repo_name|>", "<|file_sep|>", "<|sym_stub|>"]
SANGRIAS = [2, 4, 8, 12, 16, 20, 24]
VOCAB = 16384
_RE_SANGRIA = re.compile("\n(?:" + "|".join(" {%d}" % k for k in sorted(SANGRIAS, reverse=True)) + ")")
PATRON_QWEN2 = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
                r"|\s*[\r\n]+|\s+(?!\S)|\s+")


def _nuevo():
    from tokenizers import Tokenizer, Regex, decoders, models, pre_tokenizers, processors, AddedToken
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PATRON_QWEN2), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tk.decoder = decoders.ByteLevel()
    tk.post_processor = processors.ByteLevel(trim_offsets=False)
    return tk, [AddedToken("\n" + " " * n, normalized=False, special=False, single_word=False) for n in SANGRIAS]


def entrenar_desde(textos, destino: Path | None, vocab: int = VOCAB):
    from tokenizers import trainers, pre_tokenizers
    tk, sangrias = _nuevo()
    # Añadir los tokens antes de entrenar les da ids que chocan con los especiales (tokenizers 0.22): se añaden después,
    # y al BPE se le pasan los trozos que quedan entre esos tramos, como los verá en inferencia.
    tr = trainers.BpeTrainer(vocab_size=vocab - len(SANGRIAS), special_tokens=ESPECIALES, min_frequency=2,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tk.train_from_iterator((t for x in textos for t in _RE_SANGRIA.split(x) if t), trainer=tr)
    tk.add_tokens(sangrias)
    comprobar(tk, vocab)
    if destino is not None:
        destino.mkdir(parents=True, exist_ok=True)
        tk.save(str(destino / "tokenizer.json"))
    return tk


def comprobar(tk, vocab: int = VOCAB):
    n = tk.get_vocab_size(with_added_tokens=True)
    assert n == vocab, f"vocabulario {n} != {vocab}"
    for i, s in enumerate(ESPECIALES):
        assert tk.token_to_id(s) == i, (s, tk.token_to_id(s))
    for k in SANGRIAS:
        i = tk.token_to_id("\n" + " " * k)
        assert i is not None and i < vocab, k
        assert tk.encode("x\n" + " " * k + "y").ids.count(i) == 1, k
    assert tk.encode("12345").ids == [tk.token_to_id(c) for c in "12345"], "los dígitos no van sueltos"


def entrenar(datos: Path, chars: int):
    from .corpus import repos

    def corpus():
        n = 0
        for r in repos(datos, "train"):
            for f in r["files"]:
                yield f["content"]; n += len(f["content"])
                if n >= chars:
                    return
    tk = entrenar_desde(corpus(), datos / "tok")
    print("tokenizador:", tk.get_vocab_size(with_added_tokens=True), "piezas", flush=True)


def cargar(datos_o_archivo):
    from tokenizers import Tokenizer
    p = Path(datos_o_archivo)
    return Tokenizer.from_file(str(p if p.suffix == ".json" else p / "tok" / "tokenizer.json"))


def comparar(datos: Path, otro: str, n: int):
    """Tokens por archivo en el corpus retenido: Arges-BPE-16k frente a otro tokenizador (p. ej. el de CHISPA-20M)."""
    from .corpus import repos
    a, b = cargar(datos), cargar(otro)
    ta = tb = ch = k = 0
    for r in repos(datos, "heldout"):
        for f in r["files"]:
            ta += len(a.encode(f["content"], add_special_tokens=False).ids)
            tb += len(b.encode(f["content"], add_special_tokens=False).ids)
            ch += len(f["content"]); k += 1
            if k >= n:
                break
        if k >= n:
            break
    res = {"archivos": k, "chars": ch, "tokens_arges": ta, "tokens_otro": tb, "chars_por_token_arges": round(ch / ta, 3),
           "chars_por_token_otro": round(ch / tb, 3), "ahorro_arges": round(1 - ta / tb, 4)}
    print(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--datos", required=True)
    ap.add_argument("--chars", type=float, default=2e8); ap.add_argument("--otro"); ap.add_argument("--archivos", type=int, default=2000)
    a = ap.parse_args()
    if a.cmd == "entrenar":
        entrenar(Path(a.datos), int(a.chars))
    elif a.cmd == "comparar":
        comparar(Path(a.datos), a.otro, a.archivos)


if __name__ == "__main__":
    main()
