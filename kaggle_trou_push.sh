#!/bin/bash
# Pousse un entraînement « film à trou » + jeu en session de fond Kaggle (T4).   bash kaggle_trou_push.sh <kernel> <NOM> "<ARGS>"   (STEPS=30000 par défaut)
K=${1:?nom du kernel}; NOM=${2:?préfixe}; ARGS=${3:?options}; DIR=$(mktemp -d); HERE="$(cd "$(dirname "$0")" && pwd)"
{ printf 'import os; os.environ.update(NOM=%s, ARGS=%s, STEPS=%s)\n' "'$NOM'" "'$ARGS'" "'${STEPS:-30000}'"; cat "$HERE/kaggle_trou.py"; } > "$DIR/run.py"
cat > "$DIR/kernel-metadata.json" <<J
{"id": "francoispatry/$K", "title": "$K", "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["francoispatry/jepa-resume-tetes"], "kernel_sources": [], "competition_sources": []}
J
head -1 "$DIR/run.py"; "$HERE/arc3/.venv/bin/kaggle" kernels push -p "$DIR" --accelerator NvidiaTeslaT4
