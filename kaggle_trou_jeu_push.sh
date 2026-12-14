#!/bin/bash
# Pousse un JEU « film à trou » (sans entraînement) en session de fond Kaggle.   bash kaggle_trou_jeu_push.sh <kernel> <kernel-source> <fichier.pt> "<nom|options ;; nom|options>"   (GPU=false devant : machine sans GPU, hors quota de sessions GPU)
K=${1:?nom du kernel}; SRC=${2:?kernel dont la sortie contient le modèle}; PRED=${3:?fichier .pt}; JEUX=${4:?jeux}; DIR=$(mktemp -d); HERE="$(cd "$(dirname "$0")" && pwd)"
{ printf 'import os; os.environ.update(PRED=%s, JEUX=%s)\n' "'$PRED'" "'$JEUX'"; cat "$HERE/kaggle_trou_jeu.py"; } > "$DIR/run.py"
cat > "$DIR/kernel-metadata.json" <<J
{"id": "francoispatry/$K", "title": "$K", "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": true, "enable_gpu": ${GPU:-true}, "enable_internet": true,
 "dataset_sources": ["francoispatry/jepa-resume-tetes"], "kernel_sources": ["francoispatry/$SRC"], "competition_sources": []}
J
head -1 "$DIR/run.py"; "$HERE/arc3/.venv/bin/kaggle" kernels push -p "$DIR" $([ "${GPU:-true}" = true ] && echo --accelerator NvidiaTeslaT4)
