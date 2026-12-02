#!/usr/bin/env bash
# Arges-40M, etapa 2 de 2: fragmentos, pruebas en GPU, entrenamiento wsd_6B, exportación y evaluación frente a CHISPA-20M.
# Corrida sin sintéticos: el 15 % de sint pasa a la corriente py (75/25 estable, 60/40 decaimiento).
# UMBRAL es obligatorio para que la decisión quede explícita: un número (p. ej. 3) o "ninguno".
# Relanzable: los pasos hechos se saltan y el entrenamiento se reanuda desde runs/arges40m/ckpt.pt.
# Uso: UMBRAL=3 nohup bash servidor/arges_entrenar.sh > logs/arges_entrenar.out 2>&1 &
set -euo pipefail
cd /workspace/chispa-lab
[ -f logs/arges_datos.done ] || { echo "falta la etapa 1 (servidor/arges_datos.sh)"; exit 1; }
: "${UMBRAL:?Fija UMBRAL: un número (mira /workspace/datos_arges/edu.json) o ninguno}"
D=/workspace/datos_arges
B20=/workspace/hf/chispa-20m-python
R=/workspace/runs/arges40m
HF=/workspace/hf/chispa-arges-40m-python
P=${PROCS:-$(python3 servidor/cpus.py)}  # CPUs que el contenedor puede usar de verdad (nproc ve las del host)
U=(); [ "$UMBRAL" = "ninguno" ] || U=(--umbral-edu "$UMBRAL")
paso() { local n=$1; shift; if [ -f "logs/$n.done" ]; then echo "ya hecho: $n"; return; fi
         echo "$(date -u +%FT%TZ) empieza $n"; "$@" > "logs/$n.log" 2>&1; touch "logs/$n.done"; }
echo "UMBRAL=$UMBRAL" > logs/arges_decisiones.txt

paso a6_py python -m arges.fragmentos --datos $D --corriente py --procs $P "${U[@]}"
paso a6_packs python -m arges.fragmentos --datos $D --corriente packs --procs $P
paso a6_packs4k python -m arges.fragmentos --datos $D --corriente packs4k --procs $P
paso a7_pruebas python -m pytest tests -q -rs          # incluye FlexAttention + compilado frente a SDPA, en esta GPU
grep -q "1 skipped" logs/a7_pruebas.log && { echo "la prueba de FlexAttention se saltó: revisar Triton"; exit 1; }
paso a8_train python -m arges.train --datos $D --out $R --compile --flex
paso a9_export python -m arges.export_hf --modelo $R/final.pt --datos $D --out $HF
paso a10_eval python -m arges.evaluar --hf $HF --datos $D --out res/arges --que bpb,cursores,repofim,evalplus --reanudar
paso a10_eval_20m python -m arges.evaluar --hf $B20 --datos $D --out res/arges_base20m --que bpb,cursores,repofim --reanudar
echo ARGES_OK | tee logs/arges.done
