# CHISPA-Arges-40M

Segundo modelo de la serie CHISPA (`esraderey/chispa-arges-40m-python`). Árges, «chispa blanca incandescente», es uno de
los tres herreros de la Teogonía; la nomenclatura deja sitio para `chispa-arges-20m/80m` o la tríada
Arges · Estéropes · Brontes. El código vive en `arges/` y no toca `chispa/` (de `chispa` solo reutiliza la descarga de
codeparrot-clean y la partición por hash de repositorio).

Estado: **código completo y probado en local; el entrenamiento real de 6.0B tokens no se ha lanzado.** Nada de este
documento es un resultado del modelo entrenado.

## Arquitectura (verificada con código)

| | CHISPA-20M | Arges-40M |
|---|---|---|
| Contrato HF | LlamaForCausalLM | Qwen3ForCausalLM |
| Vocabulario (atado) | 16,384 (26.06 %) | 16,384 (15.83 %) |
| d / capas / FFN | 320 / 12 / 864 | 384 / 20 / 1,024 |
| Atención | MHA 5/5, hd 64 | GQA 8/2, hd 64, QK-Norm |
| Contexto / rope_theta | 1,024 / 10,000 | 4,096 / 100,000 |
| Caché KV por token (bf16) | 15,360 B | 10,240 B (−33.3 %) |
| Parámetros fuera del vocabulario | 14,876,480 | 33,441,664 (+124.8 %) |
| Parámetros únicos | 20,119,360 | **39,733,120** |

`tests/test_arges.py` comprueba 39,733,120 exactos, 1,672,064 por capa, 140 matrices 2D, 79,466,240 bytes en bf16 y
10,240 B de caché KV por token. El `config.json` exportado coincide clave a clave con el del pliego.

Correcciones al pliego: CHISPA-20M tiene 20,119,360 parámetros (no 20,120,000) y 14,876,480 fuera del vocabulario (no
14,876,800), así que el aumento es +124.8 %, no +124.7 %.

## Módulos

| Módulo | Qué hace |
|---|---|
| `modelo.py` | Arquitectura con nombres de Qwen3 (exportar es copiar), máscara diagonal por documento (FlexAttention en Linux, SDPA densa en otro caso), posiciones RoPE reiniciadas en cada documento, cabezal MTP t+2 desechable, pérdida ponderada |
| `muon.py` | Muon (Nesterov 0.95, 5 pasos de Newton-Schulz en bf16, decaimiento cauto 0.01) + AdamW |
| `tok.py` | Arges-BPE-16k: entrenar, comprobar, comparar contra otro tokenizador |
| `corpus.py` | Lista blanca de licencias, filtros por AST, partición por hash de repositorio, huellas de descontaminación, clasificador educativo |
| `fim.py` | FIM PSM/SPM con cortes por AST (85 %) o de línea (15 %), clases léxicas por carácter, codificación |
| `stub.py` | Resumen de firmas para `<|sym_stub|>`, sin dependencias (el mismo código sirve para la extensión del editor) |
| `paquetes.py` | Repo-Packs de 2 a 5 archivos en orden topológico de imports locales |
| `fragmentos.py` | Corrientes `py`, `packs` (≤ 6,000 caracteres), `packs4k` (≤ 12,000) y `sint`: tokens, clase por token e inicios de documento |
| `sintetico.py` | Verificador por ejecución de los sintéticos (solo verifica; no genera) |
| `train.py` | Receta wsd_6B por fases |
| `export_hf.py` | Exportación a Qwen3ForCausalLM en safetensors bf16 con verificación numérica tras recargar |
| `evaluar.py` | Arges-Eval: BPB, cursores (coincidencia exacta, compilación, alucinación de ámbito), Repo-FIM con y sin stubs, muestras de HumanEval+/MBPP+; sirve también para CHISPA-20M |

## Receta wsd_6B tal como está implementada

- Lote de 262,144 tokens por paso (22,889 pasos). El pliego no fija el lote; es una elección.
- Calentamiento 0.15B y estable 4.65B: ventana de 2,048, mezcla `py` 60 / `packs` 25 / `sint` 15, λ_MTP 0.15, pérdida plana.
- Decaimiento 1.20B: ventana de 4,096, `packs4k` 40 % (`py` 48, `sint` 12), LR lineal a 0, λ_MTP lineal a 0 y pérdida
  ponderada: 1.35 en identificadores ligados en carga, atributos `.x` y nombres de argumentos con nombre; 0.25 en
  comentarios y docstrings. El log informa también la entropía sin ponderar (`ce`) para comparar entre fases.
- Antes del decaimiento se guarda `estable.pt` con el estado de los dos optimizadores, para poder repetir el decaimiento
  con otra mezcla sin rehacer el tramo estable.
- Cada 1,000 pasos (`--foto-cada`) se guarda una foto de los pesos fp32 en `fotos/paso-NNNNNN.safetensors`, sin pickle,
  con paso, tokens y fase en los metadatos: 22 fotos de ~165 MB (~3.6 GB). Sirven para ramificar decaimientos desde
  puntos intermedios (sin estado del optimizador) y como trayectoria de preentrenamiento desde cero para medir, fuera de
  la corrida, la compresión de checkpoints de z-space-core, cuyo benchmark publicado es de afinado (Pythia-410M, lote 1).
- **Primera corrida sin sintéticos** (decisión del 2026-12-02): el 15 % de `sint` pasa a `py`, así que la mezcla efectiva
  es `py` 75 / `packs` 25 en el tramo estable y `py` 60 / `packs4k` 40 en el decaimiento; los Repo-Packs conservan las
  proporciones del pliego. La mezcla efectiva queda en `config.json` y el log lleva `eta_h`.

## Decisiones y desviaciones respecto del pliego

1. **Pretokenizador de Qwen2.** Para que llama.cpp lo sirva sin código C++ nuevo, Arges-BPE-16k usa la expresión regular
   de Qwen2 tal cual. Consecuencia: los dígitos van sueltos en todas partes (también en `int64`, `conv2d`) y los
   identificadores se parten en los guiones bajos (`my_var` → `my`, `_var`). Los saltos con sangría (2, 4, 8, 12, 16, 20
   y 24 espacios) son tokens añadidos, que se separan antes de pretokenizar.
2. **llama.cpp no es «de fábrica».** `convert_hf_to_gguf.py` identifica el pretokenizador por un hash de la salida del
   tokenizador, y cualquier vocabulario nuevo da un hash nuevo. Hay que registrar el de Arges-BPE-16k como `qwen2` (una
   línea en `get_vocab_base_pre`, o un PR a llama.cpp). transformers 4.51+ y 5.x y vLLM lo cargan sin cambios.
3. **El ahorro de tokens no es del 16-20 % frente a CHISPA-20M.** Medido en 122 archivos retenidos del corpus local, con
   tokenizadores entrenados sobre volúmenes parecidos (43M y 50M caracteres): 4.05 frente a 3.86 caracteres por token,
   un 4.6 % menos de tokens. El tokenizador de CHISPA-20M ya fusionaba el salto con su sangría; el 16-20 % sería frente
   a un BPE que no lo hace. El servidor repite la medida con 20,000 archivos (`logs/a5_tok.log`).
4. **Decaimiento de pesos de AdamW** solo en `embed_tokens`; las ganancias de RMSNorm no decaen (llevarlas a 0 apaga la
   normalización).
5. **«En alcance»** se aproxima por archivo: nombres ligados en algún punto del archivo, imports y builtins.
6. **«Python 3.10-3.13»** no se puede comprobar por archivo: se exige que parsee con el `ast` del Python del servidor,
   lo que descarta Python 2.
7. **Licencias.** codeparrot-clean da la licencia del repositorio de origen; se guarda en cada archivo, pero no hay una
   auditoría de cabeceras archivo por archivo. Lista blanca: MIT, Apache-2.0, BSD-2/3-Clause e ISC (sale `unlicense`,
   que CHISPA-20M admitía).
8. **FIM acotado a la ventana.** Los documentos FIM de `py` se recortan a 5,500 caracteres en fronteras de línea para que
   prefijo, sufijo y medio quepan en la ventana de 2,048 (el defecto de CHISPA-1 que corrigió DESVIACIONES). Por eso hay
   dos corrientes de Repo-Packs, una por ventana. Las ventanas de entrenamiento empiezan en el inicio de un documento.
9. **SPM** sigue la variante de bigcode: `<|fim_prefix|><|fim_suffix|>suf<|fim_middle|>pre mid`.
10. **MTP** es un bloque sin atención: proyección 2d→d de [norm(h); norm(emb(t+1))], SwiGLU residual y norma, con la
    cabeza atada. Son 1,476,096 parámetros que la exportación descarta.
11. **Texto con tokens de control.** Un archivo que contiene `<|endoftext|>` literal se codifica como texto, nunca como
    token de control (las pruebas lo encontraron en este mismo repositorio).
12. **Alucinación de ámbito.** Con un oráculo (lo generado = la verdad), el detector marca un 2.5 % de falsos positivos
    por nombres que vienen de `import *`: ese es el suelo de la métrica. Los cursores se limitan a sentencias de
    ≤ 300 caracteres para que la verdad quepa en los 128 tokens de generación.

Afirmaciones del pliego que este código no verifica: el alcance «~4.8× real» con compresión de sangría, el tamaño
Q4_K_M de ~25 MB, la meta de compilación > 96 % y cualquier cifra de calidad del modelo entrenado.

## Volumen de datos

Con la muestra local de codeparrot-clean (10,483 registros) se acepta el 43 %: 42 % cae por licencia, 7.6 % no parsea
(sobre todo Python 2), 5.8 % supera el 65 % de literales y 1.5 % es autogenerado. Extrapolado a los 5.36M registros:
unos 2.3M archivos y ~5.4B tokens únicos de entrenamiento (sin el 3 % retenido), antes del clasificador educativo. Si
el umbral deja, por ejemplo, un tercio (~1.8B), la corriente `py` (~3.5B tokens en toda la receta) vería los datos unas
2 veces; el umbral
se elige mirando `edu.json` después de `puntuar`.

## Ensayo local (RTX 4060, 2026-12-02)

- `python -m pytest tests -q`: 13 pruebas pasan (arquitectura exacta, aislamiento por documento, exportación a Qwen3,
  pérdida y MTP, Muon y decaimiento cauto, tokenizador, FIM, clases léxicas, stubs, Repo-Packs, filtros del corpus,
  mezcla sin sintéticos, entrenamiento de punta a punta con fotos) y 1 se salta: FlexAttention compilada, que necesita Triton y corre en el servidor.
- Corpus local → tokenizador de 16,384 piezas → fragmentos `py` (7.4M tokens), `packs`, `packs4k`.
- Entrenamiento del modelo completo de 39.7M con `--escala 5e-4`: 46 pasos, 3.0M tokens, ~17,500 tok/s con ventana de
  2,048 y ~13,000 con 4,096 (SDPA sin compilar). Entropía de 9.78 a ~5.4-6.0; en el paso 37 entra el decaimiento
  (ventana de 4,096, pérdida ponderada, λ_MTP a 0).
- Exportación: 39,733,120 parámetros únicos, diferencia máxima de logits 3.8e-6 en fp32 y 2.9e-6 tras recargar el bf16
  desde disco; sin archivos con pickle.
- Arges-Eval corre de punta a punta sobre el modelo de humo y sobre CHISPA-20M. Sus cifras no significan nada con 3M
  tokens y 30-64 cursores, y no se reportan.

## Lanzamiento en RunPod (corrida sin sintéticos)

Pod: 1× **H100 SXM 80 GB** (la misma GPU que B20, así la estimación de velocidad tiene ancla), ≥ 16 vCPU y ≥ 125 GB de
RAM, plantilla RunPod PyTorch 2.8 (CUDA 12.8), 50 GB de disco de contenedor y **150 GB de volumen** en `/workspace`.
Pico de disco esperado, extrapolado de la muestra local: ~13 GB de crudos de codeparrot-clean, ~5 GB de corpus
filtrado, ~8 GB de cubetas temporales y ~30-35 GB de fragmentos tokenizados (3 bytes por token): unos 60 GB. Los
procesos paralelos salen de `servidor/cpus.py` (CPUs del cgroup, tope 24), porque `nproc` puede ver las del host.
Los dos scripts paran en el primer error y son relanzables: cada paso deja `logs/<paso>.done` y el entrenamiento se
reanuda desde `ckpt.pt`.

Vigilancia: `servidor/vigia.py` corre en el PC local, consulta el pod por SSH cada 5 minutos con `servidor/estado.py`
(solo lectura), anota cada estado en `logs_servidor/arges_vigia.jsonl` y termina al primer evento que pida atención:
etapa terminada, script caído, pérdida NaN, ETA > 10 h, log de entrenamiento parado 20 minutos, disco ≥ 90 %, pod
inalcanzable 30 minutos, y los hitos de inicio del entrenamiento y del decaimiento. Si el PC se duerme, la vigilancia se
pausa pero la corrida sigue en el pod.

1. Poner el código en `/workspace/chispa-lab` (clonar `esraderey/chispa` después de subir Arges, o copiarlo).
2. Etapa 1, datos (~2-3 h, casi todo CPU):
   `nohup bash servidor/arges_datos.sh > logs/arges_datos.out 2>&1 &`
   Al terminar imprime los filtros del corpus y `edu.json`: archivos y fracción de caracteres que deja cada umbral del
   clasificador educativo (HuggingFaceTB/python-edu-scorer, BERT de regresión 0-5, Apache-2.0).
3. Elegir `UMBRAL` con esa tabla. La corriente `py` consume ~3.5B tokens en toda la receta: si el umbral deja menos de
   ~1.2B tokens, los datos se repetirían más de 3 veces.
4. Etapa 2, entrenamiento:
   `UMBRAL=3 nohup bash servidor/arges_entrenar.sh > logs/arges_entrenar.out 2>&1 &`
   Antes de entrenar corre las pruebas en la GPU, incluida FlexAttention compilada frente a SDPA (valores y gradientes);
   si esa prueba se salta o falla, para. Esa prueba no se pudo correr en local (Windows no tiene Triton).
5. A los ~10 minutos, mirar `tok_s` y `eta_h` en `logs/a8_train.log`. Estimación a priori: B20 iba a ~811k tok/s y
   Arges hace ~2.5× más FLOPs por token con ventana de 2,048, así que cabe esperar ~250-350k tok/s: 5-7 h de
   entrenamiento, más la etapa 1 y ~1 h de evaluación, del orden de 25-35 USD. Si `eta_h` pasa de ~10 h, conviene parar
   y revisar antes de seguir gastando.
6. Traer de vuelta: `hf/chispa-arges-40m-python`, `res/arges`, `res/arges_base20m`, `logs/`, `runs/arges40m/config.json`,
   `log.jsonl`, `estable.pt` y `fotos/` (~3.6 GB, para el experimento de z-space), y `datos_arges/repos/stats.json`, `edu.json` y `tok/*.json`. Las muestras de HumanEval+/MBPP+
   (`res/arges/*.jsonl`) se ejecutan aparte, en un sandbox, con `evalplus.evaluate`.

## Formato de inferencia (extensión del editor)

```
<|repo_name|>usuario/repo
<|file_sep|>pkg/util.py
<|sym_stub|>def suma(a: int, b: int) -> int: ...
<|file_sep|>pkg/main.py
<|fim_prefix|>…prefijo…<|fim_suffix|>…sufijo…<|fim_middle|>
```

El resumen se obtiene con `arges.stub.stub(src)`; la generación termina en `<|endoftext|>` o en cualquier otro token de control.
