# CHISPA-Arges-40M

Segundo modelo de la serie CHISPA (`esraderey/chispa-arges-40m-python`). Árges, «chispa blanca incandescente», es uno de
los tres herreros de la Teogonía; la nomenclatura deja sitio para `chispa-arges-20m/80m` o la tríada
Arges · Estéropes · Brontes. El código vive en `arges/` y no toca `chispa/` (de `chispa` solo reutiliza la descarga de
codeparrot-clean y la partición por hash de repositorio).

Estado: **entrenado el 2026-12-02** (6.0B tokens, sin sintéticos, una H100 SXM de RunPod) y publicado en
https://huggingface.co/esraderey/chispa-arges-40m-python. Los resultados de esa corrida están en la sección siguiente;
el resto del documento describe el diseño y el código.

## Corrida del 2026-12-02

Pod `arges-40m`: 1× H100 SXM 80 GB, 17 CPU de cuota, 188 GB de RAM; 10.9 h de pod y ~48 USD en total (4.39 USD/h),
incluidos ~35 minutos perdidos en tres fallos que se corrigieron sobre la marcha (al final de esta sección). Código:
`c8b8bba+cambios`, con el sha256 del paquete en `res/arges/CODIGO.txt`.

**Corpus.** De 5,361,373 archivos de codeparrot-clean se acepta el 46.3 % (2,482,063). Rechazos: licencia 2,066,260,
no parsea 453,381, literales 237,695, autogenerado 120,709, caracteres de control 1,256 y anidamiento patológico 9.
Partición: 226,119 repositorios y 2,406,925 archivos de entrenamiento (23.3 mil millones de caracteres); 6,958 y 75,138
retenidos. Detalle en `res/arges/stats.json`.

**Umbral educativo.** Tabla de `res/arges/edu.json` (fracción de caracteres que deja cada umbral): 1.5 → 90 %, 2.0 → 57 %,
2.5 → 20 %, 3.0 → 5.3 %. Se eligió **2.0**: quita el 43 % peor y la corriente `py` se repite 1.7 veces en la receta; con
2.5 se habría repetido unas 4 veces con los mismos cortes FIM, por encima del límite de 3 que fija este documento.

**Corrientes** (tras la descontaminación: 8,076 copias de archivos retenidos, 1,554 coincidencias de texto y 7 de AST
con HumanEval+/MBPP+, en cada corriente):

| Corriente | Documentos | Tokens | Pasadas en la receta |
|---|---|---|---|
| `py` (umbral 2.0) | 1,749,786 | 2.54 mil millones | 1.70 |
| `packs` (≤ 6,000 caracteres) | 461,635 | 0.61 mil millones | 1.97 |
| `packs4k` (≤ 12,000 caracteres) | 469,994 | 1.00 mil millones | 0.48 |

En `py`, el 50 % de los documentos es plano y el resto FIM, mitad PSM y mitad SPM, con el 85 % de los cortes en nodos
del AST. Tokens por clase léxica: 58 % código, 23 % identificadores ponderados, 19 % comentarios y docstrings.

**Tokenizador.** Sobre 20,000 archivos retenidos: 3.967 caracteres por token frente a 3.783 del de CHISPA-20M, un
4.64 % menos de tokens. Confirma la medida local (punto 3 de las desviaciones).

**Entrenamiento.** 22,889 pasos y 6,000,214,016 tokens en 4.41 h: ~400k tok/s con ventana de 2,048 y ~315k con 4,096
(FlexAttention compilada), GPU al 99 %. Entropía cruzada sin ponderar:

| Paso | Tokens | Fase | `ce` | MTP |
|---|---|---|---|---|
| 1,260 | 0.33B | estable | 1.77 | 2.36 |
| 6,300 | 1.65B | estable | 1.41 | 1.85 |
| 18,300 | 4.80B | estable | 1.38 | 1.81 |
| 18,320 | 4.80B | decaimiento (4,096) | 1.31 | 1.71 |
| 22,888 | 6.00B | final | **1.207** | — |

Pérdida ponderada final 1.050, sin valores no finitos. La norma del gradiente (registrada cada 20 pasos) se mueve entre
0.15 y 0.55 en el tramo estable, con dos picos aislados (4.97 en el paso 15,260 y 1.41 en el 16,380) que no se notan en
la pérdida; en el decaimiento no pasa de 0.87 y acaba en 0.09. `estable.pt` se guardó en el paso 18,311 y hay 22 fotos fp32 (`paso-001000` … `paso-022000`). Log completo en
`res/arges/log.jsonl`.

**Exportación.** 39,733,120 parámetros; diferencia máxima de logits 7.6e-5 en fp32 y 5.8e-5 al recargar el bf16;
sha256 de `model.safetensors`: `02736c44…`. Los artefactos pesados (fotos, `estable.pt`, `final.pt`) no están en el
repositorio; sus sha256 están en `res/arges/sumas.txt`.

**Arges-Eval** sobre los repositorios retenidos (`res/arges/arges_eval.json` y `res/arges_base20m/arges_eval.json`).
CHISPA-20M se mide con el mismo protocolo; no es una comparación controlada (la mitad de parámetros, ventana de 1,024
y 521M tokens).

| Métrica | Arges-40M | CHISPA-20M |
|---|---|---|
| Bits por byte (2,000 archivos, 22.9 MB) | **0.443** | 0.590 |
| Cursores: completado exacto (n = 20,000) | **7.9 %** | 0.3 % |
| Cursores: primera línea exacta | **9.0 %** | 1.9 % |
| Cursores: compila | **97.6 %** | 23.7 % |
| Cursores: compila en completados multilínea | **86.8 %** (2,018) | 13.1 % (15,763) |
| Cursores: fuera de ámbito (entre los que compilan) | **4.3 %** | 10.8 % |
| Repo-FIM sin contexto: resto de línea / símbolo (n = 5,000) | **16.1 % / 50.9 %** | 1.1 % / 6.6 % |
| Repo-FIM con stubs: resto de línea / símbolo | 12.7 % / 42.3 % | — |
| HumanEval+ pass@1 (voraz) | 1.8 % | — |
| MBPP+ pass@1 (voraz) | 0.0 % | — |

- CHISPA-20M casi nunca para a tiempo: genera varias líneas en el 79 % de los cursores y rompe el archivo. De ahí la
  diferencia en compilación.
- **Los stubs no mejoran Repo-FIM en esta medición, en contra de lo esperado.** Hipótesis aún sin comprobar: la
  cabecera de stubs ocupa parte de la ventana y `ajustar` recorta entonces el prefijo del archivo, con lo que en
  archivos largos desaparecen sus líneas de `import`, que son la pista más fuerte. Falta repetir la medida con la misma
  ventana del archivo en las dos condiciones.
- HumanEval+ y MBPP+ se ejecutaron en el propio pod con `evalplus.evaluate` (`res/arges/*_eval_results.json`). Sus
  prompts son enunciados en lenguaje natural; en MBPP+ el modelo trata el enunciado como la cabecera de un módulo y
  escribe imports.
- La meta del pliego de compilación > 96 % se cumple con la definición de Arges-Eval.

**Fallos de la corrida y arreglos** (incluidos en este código):

1. `a2_agrupar` murió con `RecursionError`: `ast.parse` acepta expresiones de miles de términos que `ast.dump` (la huella
   de descontaminación) no puede recorrer. Ahora esos archivos se rechazan como `anidado`, y cualquier otro archivo o
   repositorio patológico se cuenta como `excepcion` en vez de tumbar la etapa. Se silenciaron además los
   `SyntaxWarning` del tokenizador de Python 3.12.
2. `a7_pruebas`: la prueba de anidamiento extremo dependía del límite de recursión, que en la GPU otra prueba anterior
   deja más alto (probablemente al compilar con torch.compile; no se comprobó). La prueba fija ahora el límite.
3. `a10_eval` se quedó sin memoria en Repo-FIM: con relleno a la izquierda, SDPA cae al kernel matemático, y 64 prompts
   de ~4,096 tokens pidieron 38 GiB. `generar` ahora limita lote × L² (2^28) y `--reanudar` conserva las partes ya
   medidas si los pesos son los mismos (sha256).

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
| `evaluar.py` | Arges-Eval: BPB, cursores (coincidencia exacta, compilación, alucinación de ámbito), Repo-FIM con y sin stubs, muestras de HumanEval+/MBPP+; sirve también para CHISPA-20M. Lotes de generación acotados por memoria y `--reanudar` |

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

Afirmaciones del pliego que este código no verifica: el alcance «~4.8× real» con compresión de sangría y el tamaño
Q4_K_M de ~25 MB. La meta de compilación > 96 % se midió en la corrida (97.6 %).

## Volumen de datos

Con la muestra local de codeparrot-clean (10,483 registros) se acepta el 43 %: 42 % cae por licencia, 7.6 % no parsea
(sobre todo Python 2), 5.8 % supera el 65 % de literales y 1.5 % es autogenerado. Extrapolado a los 5.36M registros:
unos 2.3M archivos y ~5.4B tokens únicos de entrenamiento (sin el 3 % retenido), antes del clasificador educativo. Si
el umbral deja, por ejemplo, un tercio (~1.8B), la corriente `py` (~3.5B tokens en toda la receta; ~4.3B sin
sintéticos) vería los datos unas 2 veces; el umbral se elige mirando `edu.json` después de `puntuar`. En la corrida real
se aceptó el 46.3 % y, con umbral 2.0, `py` quedó en 2.54B tokens: menos de lo extrapolado, porque los FIM se recortan
a 5,500 caracteres y la descontaminación quita copias.

## Ensayo local (RTX 4060, 2026-12-02)

- `python -m pytest tests -q`: 15 pruebas pasan (arquitectura exacta, aislamiento por documento, exportación a Qwen3,
  pérdida y MTP, Muon y decaimiento cauto, tokenizador, FIM, clases léxicas, stubs, Repo-Packs, filtros del corpus,
  mezcla sin sintéticos, entrenamiento de punta a punta con fotos, anidamiento extremo y lotes de generación acotados)
  y 1 se salta: FlexAttention compilada, que necesita Triton y corre en el servidor (en la H100 pasó).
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

Vigilancia: `servidor/vigia.py --runpod` corre en el PC local, consulta el pod por SSH cada 5 minutos con `servidor/estado.py`
(solo lectura), anota cada estado en `logs_servidor/arges_vigia.jsonl` y termina al primer evento que pida atención:
etapa terminada, script caído, pérdida NaN, ETA > 10 h, log de entrenamiento parado 20 minutos, disco ≥ 90 %, pod
inalcanzable 30 minutos, y los hitos de inicio del entrenamiento y del decaimiento. Si el PC se duerme, la vigilancia se
pausa pero la corrida sigue en el pod.

1. Crear el pod y poner el código en `/workspace/chispa-lab`. Con `servidor/runpod_pod.py` (API REST v2 de RunPod, solo
   biblioteca estándar):
   - `guardar-clave` pide la clave sin eco, la prueba con una consulta de solo lectura y la guarda en
     `~/.runpod/api_key` con permisos solo para el usuario. La clave va únicamente en la cabecera `Authorization`.
   - `catalogo` lista las H100 con precio por hora y disponibilidad; `crear --gpu ID --si` crea el pod (sin `--si`
     solo muestra la petición) con la clave pública `chispa_gpu` en `PUBLIC_KEY` y el puerto 22 expuesto.
   - `estado --esperar` espera al SSH directo; `subir` copia el árbol de trabajo empaquetado (también los cambios sin
     commit) y anota en `CODIGO.txt` el commit base y el sha256 del paquete, que el trainer registra como `commit`.
   - `lanzar datos`, `lanzar entrenar --umbral X`, `traer [--pesados]`, `parar --si`, `arrancar --si`, `borrar --si`.
2. Etapa 1, datos (~2-3 h, casi todo CPU):
   `nohup bash servidor/arges_datos.sh > logs/arges_datos.out 2>&1 &`
   Al terminar imprime los filtros del corpus y `edu.json`: archivos y fracción de caracteres que deja cada umbral del
   clasificador educativo (HuggingFaceTB/python-edu-scorer, BERT de regresión 0-5, Apache-2.0).
3. Elegir `UMBRAL` con esa tabla. La corriente `py` consume ~3.5B tokens en toda la receta (~4.3B sin sintéticos): si
   el umbral deja menos de ~1.2B tokens (~1.4B sin sintéticos), los datos se repetirían más de 3 veces.
4. Etapa 2, entrenamiento:
   `UMBRAL=2.0 nohup bash servidor/arges_entrenar.sh > logs/arges_entrenar.out 2>&1 &`
   Antes de entrenar corre las pruebas en la GPU, incluida FlexAttention compilada frente a SDPA (valores y gradientes);
   si esa prueba se salta o falla, para. Esa prueba no se pudo correr en local (Windows no tiene Triton).
5. A los ~10 minutos, mirar `tok_s` y `eta_h` en `logs/a8_train.log`. Estimación a priori: B20 iba a ~811k tok/s y
   Arges hace ~2.5× más FLOPs por token con ventana de 2,048, así que cabe esperar ~250-350k tok/s: 5-7 h de
   entrenamiento, más la etapa 1 y ~1 h de evaluación, del orden de 25-35 USD. Si `eta_h` pasa de ~10 h, conviene parar
   y revisar antes de seguir gastando. Real: ~400k tok/s y 4.4 h de entrenamiento; la etapa 1 tardó ~2 h (el puntuado
   educativo, 1.3 h, va con un solo proceso y la GPU casi ociosa) y la evaluación ~1.4 h sin contar el fallo, con un
   total de ~48 USD.
6. Traer de vuelta: `hf/chispa-arges-40m-python`, `res/arges`, `res/arges_base20m`, `logs/`, `runs/arges40m/config.json`,
   `log.jsonl`, `estable.pt`, `final.pt` y `fotos/` (~3.8 GB, para el experimento de z-space), y
   `datos_arges/repos/stats.json`, `edu.json` y `tok/*.json`. Las muestras de HumanEval+/MBPP+ (`res/arges/*.jsonl`)
   se ejecutan en un sandbox con `evalplus.evaluate`; en esta corrida, en el propio pod, que es desechable.

## Formato de inferencia (extensión del editor)

```
<|repo_name|>usuario/repo
<|file_sep|>pkg/util.py
<|sym_stub|>def suma(a: int, b: int) -> int: ...
<|file_sep|>pkg/main.py
<|fim_prefix|>…prefijo…<|fim_suffix|>…sufijo…<|fim_middle|>
```

El resumen se obtiene con `arges.stub.stub(src)`; la generación termina en `<|endoftext|>` o en cualquier otro token de control.
