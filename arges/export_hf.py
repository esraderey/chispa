"""Exporta un checkpoint de Arges a Qwen3ForCausalLM (safetensors, bf16, sin código remoto) y verifica la equivalencia.

Los nombres de parámetros ya son los de Qwen3, así que la conversión es una copia con prefijo "model."; el cabezal MTP se
descarta. Verificaciones: (1) logits del modelo de HF en memoria frente al propio en fp32; (2) recarga desde disco del
directorio exportado (bf16) frente al propio con los pesos redondeados a bf16; (3) recuento de parámetros únicos;
(4) ningún archivo con pickle. config.json lleva rope_theta en la raíz (transformers 4.51+, vLLM, llama.cpp) además de
rope_parameters (transformers 5).

Uso: python -m arges.export_hf --modelo RUN/final.pt --datos DATOS_ARGES --out hf/chispa-arges-40m-python
"""
from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path

import torch

from .modelo import cargar_modelo
from .tok import ESPECIALES


def qwen3_config(c):
    from transformers import Qwen3Config
    return Qwen3Config(vocab_size=c.vocab, hidden_size=c.d, intermediate_size=c.ffn, num_hidden_layers=c.n_layer,
                       num_attention_heads=c.n_head, num_key_value_heads=c.n_kv, head_dim=c.hd, hidden_act="silu",
                       max_position_embeddings=c.ctx, rms_norm_eps=c.eps, rope_theta=c.theta, tie_word_embeddings=True,
                       attention_bias=False, use_sliding_window=False, bos_token_id=c.eot, eos_token_id=c.eot,
                       pad_token_id=ESPECIALES.index("<|fim_pad|>"))


def a_hf(m):
    from transformers import Qwen3ForCausalLM
    c = m.c
    hf = Qwen3ForCausalLM(qwen3_config(c))
    sd = {"model." + k: v for k, v in m.state_dict().items() if not k.startswith("mtp.")}
    faltan, sobran = hf.load_state_dict(sd, strict=False)
    faltan = [k for k in faltan if k != "lm_head.weight"]
    assert not faltan and not sobran, (faltan, sobran)
    hf.tie_weights()
    assert hf.lm_head.weight.data_ptr() == hf.model.embed_tokens.weight.data_ptr(), "la cabeza no quedó atada"
    return hf.eval()


def dif_logits(m, hf, n=200, seed=0):
    x = torch.randint(0, m.c.vocab, (2, n), generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        return float((m.logits(m(x)).float() - hf(x).logits.float()).abs().max())


def convertir(ruta, datos, out, tol=2e-3):
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
    m, ck = cargar_modelo(ruta, "cpu"); m.eval().float()
    hf = a_hf(m)
    d1 = dif_logits(m, hf)
    assert d1 < tol, f"los logits no coinciden en memoria: {d1}"
    n_hf = sum(p.numel() for p in hf.parameters())
    assert n_hf == m.n_params(), (n_hf, m.n_params())
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    hf.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    cfg = json.load(open(out / "config.json"))
    cfg.update({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "rope_theta": m.c.theta,
                "torch_dtype": "bfloat16", "use_sliding_window": False, "tie_word_embeddings": True})
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    tk = PreTrainedTokenizerFast(tokenizer_file=str(Path(datos) / "tok" / "tokenizer.json"),
                                 eos_token="<|endoftext|>", bos_token="<|endoftext|>", pad_token="<|fim_pad|>",
                                 additional_special_tokens=ESPECIALES[1:4] + ESPECIALES[5:])
    tk.model_max_length = m.c.ctx
    tk.save_pretrained(out)
    # recarga desde disco y compara con el modelo propio redondeado a bf16
    hf2 = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    m16 = cargar_modelo(ruta, "cpu")[0].eval()
    with torch.no_grad():
        for p in m16.parameters():
            p.copy_(p.to(torch.bfloat16).float())
    d2 = dif_logits(m16, hf2)
    assert d2 < tol, f"los logits no coinciden tras recargar: {d2}"
    prohibidos = [p.name for p in out.iterdir() if p.suffix in (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt")]
    assert not prohibidos, prohibidos
    st = out / "model.safetensors"
    info = {"origen": str(ruta), "paso": ck.get("step"), "tokens": ck.get("tokens"), "params_unicos": n_hf,
            "bytes_safetensors": st.stat().st_size, "sha256_safetensors": hashlib.sha256(st.read_bytes()).hexdigest(),
            "dif_max_logits_fp32": d1, "dif_max_logits_recarga_bf16": d2, "mtp_descartado": m.c.mtp}
    json.dump(info, open(out / "arges_export.json", "w"), indent=1)
    print(json.dumps(info, indent=1), flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True); ap.add_argument("--datos", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    convertir(a.modelo, a.datos, a.out)


if __name__ == "__main__":
    main()
