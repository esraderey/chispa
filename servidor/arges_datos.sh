#!/usr/bin/env bash
# Arges-40M, etapa 1 de 2: corpus, huellas, clasificador educativo y tokenizador. Termina mostrando cuánto corpus deja
# cada umbral del clasificador; con eso se elige UMBRAL para la etapa 2 (servidor/arges_entrenar.sh).
# Relanzable: cada paso deja logs/<paso>.done y se salta si ya está.
# Uso: nohup bash servidor/arges_datos.sh > logs/arges_datos.out 2>&1 &
set -euo pipefail
cd /workspace/chispa-lab
mkdir -p logs
D=/workspace/datos_arges
B20=/workspace/hf/chispa-20m-python
P=${PROCS:-$(python3 servidor/cpus.py)}  # CPUs que el contenedor puede usar de verdad (nproc ve las del host)
paso() { local n=$1; shift; if [ -f "logs/$n.done" ]; then echo "ya hecho: $n"; return; fi
         echo "$(date -u +%FT%TZ) empieza $n"; "$@" > "logs/$n.log" 2>&1; touch "logs/$n.done"; }

paso a0_pip python -m pip install -q --break-system-packages tokenizers transformers safetensors huggingface_hub evalplus pytest
nvidia-smi --query-gpu=name,memory.total --format=csv > logs/gpu.txt; df -h /workspace >> logs/gpu.txt
paso a0_b20 python -c "from huggingface_hub import snapshot_download as s; s('esraderey/chispa-20m-python', local_dir='$B20')"
paso a1_descargar python -m chispa.data descargar --out /workspace/datos
paso a2_agrupar python -m arges.corpus agrupar --raw /workspace/datos/raw --out $D --procs $P
paso a3_huellas python -m arges.corpus huellas --datos $D
paso a4_puntuar python -m arges.corpus puntuar --datos $D
paso a5_tok python -m arges.tok entrenar --datos $D --chars 2e8
paso a5_tok_comparar python -m arges.tok comparar --datos $D --otro $B20/tokenizer.json --archivos 20000
echo "filtros del corpus:"; python -c "import json; print(json.dumps(json.load(open('$D/repos/stats.json')), indent=1))"
echo "corpus que deja cada umbral del clasificador (elegir UMBRAL para la etapa 2):"; cat $D/edu.json
echo ARGES_DATOS_OK | tee logs/arges_datos.done
