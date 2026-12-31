#!/bin/bash
# Pousse un entraînement « film à trou au bras » en session de fond Kaggle (T4).   bash kaggle_trou_bras_push.sh <kernel> <NOM> "<ARGS>"   (STEPS=30000, EVERY=5000 par défaut ; KSRC=<kernel> INIT=<fichier> : repart de la sortie d'un autre kernel)
K=${1:?nom du kernel}; NOM=${2:?préfixe}; ARGS=${3:?options}; DIR=$(mktemp -d); HERE="$(cd "$(dirname "$0")" && pwd)"
{ printf 'import os; os.environ.update(NOM=%s, ARGS=%s, STEPS=%s, EVERY=%s, INIT=%s)\n' "'$NOM'" "'$ARGS'" "'${STEPS:-30000}'" "'${EVERY:-5000}'" "'${INIT:-}'"; cat "$HERE/kaggle_trou_bras.py"; } > "$DIR/run.py"
KS=""; [ -n "$KSRC" ] && KS="\"francoispatry/$KSRC\""
cat > "$DIR/kernel-metadata.json" <<J
{"id": "francoispatry/$K", "title": "$K", "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["francoispatry/bebe-bras2b"], "kernel_sources": [$KS], "competition_sources": []}
J
head -1 "$DIR/run.py"; "$HERE/arc3/.venv/bin/kaggle" kernels push -p "$DIR" --accelerator NvidiaTeslaT4
